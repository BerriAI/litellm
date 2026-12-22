"""The Logs page read from the ClickHouse ``spend_logs`` table the ``clickhouse`` callback writes."""

import asyncio
import re
from collections.abc import Awaitable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from functools import cache
from itertools import chain
from math import isfinite
from types import MappingProxyType
from typing import Final, Protocol, TypeVar

from fastapi import status
from pydantic import TypeAdapter, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.integrations.clickhouse.clickhouse_batch_logger import clickhouse_storage_from_env
from litellm.litellm_core_utils.secret_redaction import redact_tokens
from litellm.proxy._types import ProxyException
from litellm.rust_bridge.clickhouse import (
    SpendLogCount,
    SpendLogFilter,
    SpendLogLookup,
    SpendLogPage,
    SpendLogSessionRequestCount,
    SpendLogSessionRequests,
)

SETTING: Final = "read_spend_logs_from_clickhouse"
_TOKEN_MASKING_SETTING: Final = "redact_tokens_in_spend_logs"
_EPOCH: Final = datetime.fromtimestamp(0, tz=timezone.utc)
_JSON_OBJECT: Final = TypeAdapter(dict[str, object])
_JSON: Final = TypeAdapter(object)
_QUOTED: Final = re.compile(r"'([^']*)'")
_DECIMAL: Final = re.compile(r"-?[0-9]+")
_STORAGE_ERRORS: Final = (ValueError, RuntimeError, OSError)
_DATETIME64_MS: Final = (-2_208_988_800_000, 10_413_791_999_999)
_INT64_MAX: Final = 2**63 - 1
_NO_PAYLOAD: Final[tuple[object, ...]] = (None, "", {}, [])
_CREDENTIAL_FILTER: Final[Mapping[bool | None, str]] = MappingProxyType({None: "", True: "true", False: "false"})
_First = TypeVar("_First")
_Second = TypeVar("_Second")


class SpendLogReader(Protocol):
    async def list_spend_logs(self, params: SpendLogPage, *, descending: bool) -> Sequence[Mapping[str, object]]: ...

    async def count_spend_logs(self, params: SpendLogCount) -> Sequence[Mapping[str, object]]: ...

    async def list_session_spend_logs(self, params: SpendLogSessionRequests) -> Sequence[Mapping[str, object]]: ...

    async def count_session_spend_logs(self, params: SpendLogSessionRequestCount) -> Sequence[Mapping[str, object]]: ...

    async def spend_log_payload(self, params: SpendLogLookup) -> Sequence[Mapping[str, object]]: ...


@cache
def process_storage() -> SpendLogReader:
    return clickhouse_storage_from_env()


@dataclass(frozen=True, slots=True, kw_only=True)
class SpendLogListRequest:
    """One page of spend logs for a proxy admin, as the Logs page asked for it."""

    page: int
    page_size: int
    count_cap: int
    start: datetime | None = None
    end: datetime | None = None
    api_key: str | None = None
    team_id: str | None = None
    user_id: str | None = None
    request_id: str | None = None
    model: str | None = None
    model_id: str | None = None
    model_group: str | None = None
    end_user: str | None = None
    key_alias: str | None = None
    session_id: str | None = None
    status_filter: str | None = None
    cache_hit_filter: str | None = None
    min_spend: float | None = None
    max_spend: float | None = None
    error_message: str | None = None
    excluded_api_keys: Sequence[str] = ()
    span_type: str | None = None
    span_call_types: Mapping[str, Sequence[str]] = field(default_factory=lambda: MappingProxyType({}))
    search: str | None = None
    search_all_time: bool = False
    used_client_oauth_token: bool | None = None
    sort_by: str = "startTime"
    sort_order: str | None = None


def quoted_literals(sql: str) -> tuple[str, ...]:
    """The string literals of a SQL list such as ``('a', 'b')``, so a ClickHouse read names the same values."""
    return tuple(_QUOTED.findall(sql))


def enabled(general_settings: Mapping[str, object]) -> bool:
    return general_settings.get(SETTING) is True


def masks_tokens(general_settings: Mapping[str, object]) -> bool:
    return general_settings.get(_TOKEN_MASKING_SETTING) is True


def _bad_request(param: str, message: str) -> ProxyException:
    return ProxyException(message=message, type="bad_request", param=param, code=status.HTTP_400_BAD_REQUEST)


def page_refusal(page: int, page_size: int) -> ProxyException | None:
    return _bad_request("page", "page is out of range") if page * page_size > _INT64_MAX else None


def refusal(
    *, error_code: str | None, min_spend: float | None, max_spend: float | None, page: int, page_size: int
) -> ProxyException | None:
    """Why a ClickHouse read cannot answer these Logs page query parameters, as the 400 to raise."""
    if error_code is not None:
        return _bad_request("error_code", "error_code is not supported when spend logs are read from ClickHouse")
    non_finite: Final = next(
        (
            name
            for name, bound in (("min_spend", min_spend), ("max_spend", max_spend))
            if bound is not None and not isfinite(bound)
        ),
        None,
    )
    if non_finite is not None:
        return _bad_request(non_finite, f"{non_finite} must be a finite number")
    return page_refusal(page, page_size)


def matches_nothing(request: SpendLogListRequest) -> bool:
    """A blank ``request_id`` or ``status_filter`` names a value no stored request has."""
    return "" in (request.request_id, request.status_filter)


def _unix_ms(moment: datetime) -> int:
    return (moment - _EPOCH) // timedelta(milliseconds=1)


def _datetime64_ms(moment: datetime) -> int:
    earliest, latest = _DATETIME64_MS
    return min(max(_unix_ms(moment), earliest), latest)


def window_ms(start: datetime | None, end: datetime | None, now: datetime) -> tuple[int, int]:
    """
    An id lookup carries no window, so it reads from the epoch to a day past ``now``. A bound outside
    what ``DateTime64(3)`` holds is moved to the nearest one it does.
    """
    return (
        0 if start is None else _datetime64_ms(start),
        _datetime64_ms(now + timedelta(days=1) if end is None else end),
    )


def span_filter(span_type: str | None, call_types: Mapping[str, Sequence[str]]) -> tuple[tuple[str, ...], int]:
    """The call types a span type keeps or drops. ``llm`` is every row no other span type claims."""
    if span_type is None:
        return (), 0
    if span_type == "llm":
        return tuple(chain.from_iterable(call_types.values())), 1
    return tuple(call_types.get(span_type, ())), 0


def filter_params(request: SpendLogListRequest, now: datetime) -> SpendLogFilter:
    start_ms, end_ms = window_ms(request.start, request.end, now)
    span_call_types, span_excluded = span_filter(request.span_type, request.span_call_types)
    return SpendLogFilter(
        start_ms=start_ms,
        end_ms=end_ms,
        has_api_key=int(request.api_key is not None),
        api_key=request.api_key or "",
        has_team_id=int(request.team_id is not None),
        team_id=request.team_id or "",
        has_user_id=int(request.user_id is not None),
        user_id=request.user_id or "",
        request_id=request.request_id or "",
        has_model=int(request.model is not None),
        model=request.model or "",
        has_model_id=int(request.model_id is not None),
        model_id=request.model_id or "",
        has_model_group=int(request.model_group is not None),
        model_group=request.model_group or "",
        has_end_user=int(request.end_user is not None),
        end_user=request.end_user or "",
        has_key_alias=int(request.key_alias is not None),
        key_alias=request.key_alias or "",
        session_id=request.session_id or "",
        status=request.status_filter or "",
        cache_hit=request.cache_hit_filter or "",
        has_error_message=int(request.error_message is not None),
        error_message=request.error_message or "",
        has_min_spend=int(request.min_spend is not None),
        min_spend=request.min_spend or 0.0,
        has_max_spend=int(request.max_spend is not None),
        max_spend=request.max_spend or 0.0,
        excluded_api_keys=tuple(request.excluded_api_keys),
        span_call_types=span_call_types,
        span_excluded=span_excluded,
        has_search=int(request.search is not None),
        search=request.search or "",
        search_all_time=int(request.search is not None and request.search_all_time),
        used_client_oauth_token=_CREDENTIAL_FILTER[request.used_client_oauth_token],
        sort_by=request.sort_by,
    )


def _integer(value: object) -> int | None:
    """ClickHouse writes a 64-bit integer as a JSON number or as a quoted one, by server setting."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and _DECIMAL.fullmatch(value):
        return int(value)
    return None


def _iso(milliseconds: int | None) -> str | None:
    return None if milliseconds is None else (_EPOCH + timedelta(milliseconds=milliseconds)).isoformat()


def _stored_metadata(value: object) -> Mapping[str, object]:
    if not isinstance(value, str):
        return {}
    try:
        return _JSON_OBJECT.validate_json(value)
    except ValidationError:
        return {}


def ui_row(row: Mapping[str, object]) -> Mapping[str, object]:
    """A ClickHouse ``spend_logs`` row under the names the dashboard reads from ``LiteLLM_SpendLogs``."""
    start_ms: Final = _integer(row.get("start_ms"))
    end_ms: Final = _integer(row.get("end_ms"))
    stored: Final = _stored_metadata(row.get("metadata"))
    row_status: Final = row.get("status")
    stored_error: Final = stored.get("error_information")
    derived: Final[Mapping[str, object]] = {
        "status": row_status,
        "user_api_key": row.get("api_key"),
        **(
            {
                "error_information": {
                    **(_JSON_OBJECT.validate_python(stored_error) if isinstance(stored_error, dict) else {}),
                    "error_message": row.get("error_str"),
                }
            }
            if row_status == "failure"
            else {}
        ),
    }
    spend: Final = row.get("spend")
    return {
        "request_id": row.get("request_id"),
        "litellm_call_id": row.get("litellm_call_id"),
        "call_type": row.get("call_type"),
        "api_key": row.get("api_key"),
        "spend": float(spend) if isinstance(spend, (int, float)) else 0.0,
        "total_tokens": row.get("total_tokens"),
        "prompt_tokens": row.get("prompt_tokens"),
        "completion_tokens": row.get("completion_tokens"),
        "startTime": _iso(start_ms),
        "endTime": _iso(end_ms),
        "completionStartTime": _iso(_integer(row.get("completion_start_ms"))),
        "model": row.get("model"),
        "model_id": row.get("model_id"),
        "model_group": row.get("model_group"),
        "custom_llm_provider": row.get("custom_llm_provider"),
        "api_base": row.get("api_base"),
        "user": row.get("user"),
        "metadata": {**stored, **derived},
        "cache_hit": "True" if row.get("cache_hit") is True else "False",
        "cache_key": "",
        "request_tags": row.get("request_tags") or [],
        "team_id": row.get("team_id"),
        "organization_id": row.get("organization_id"),
        "end_user": row.get("end_user"),
        "requester_ip_address": stored.get("requester_ip_address"),
        "session_id": row.get("session_id"),
        "status": row_status,
        "mcp_namespaced_tool_name": None,
        "agent_id": None,
        "request_duration_ms": None if start_ms is None or end_ms is None else end_ms - start_ms,
        "session_total_count": 1,
    }


def page_response(
    request: SpendLogListRequest, rows: Sequence[Mapping[str, object]], counted: int
) -> Mapping[str, object]:
    """``counted`` is the number of matching rows, counted no further than one past ``request.count_cap``."""
    total_is_capped: Final = counted > request.count_cap
    total: Final = min(counted, request.count_cap)
    return {
        "data": [ui_row(row) for row in rows],
        "total": total,
        "page": request.page,
        "page_size": request.page_size,
        "total_pages": (total + request.page_size - 1) // request.page_size,
        "total_is_capped": total_is_capped,
    }


def _decoded(value: object, *, mask_tokens: bool) -> object:
    if not isinstance(value, str):
        return value
    stored: Final = redact_tokens(value, REDACTED_BY_LITELM_STRING) if mask_tokens else value
    try:
        return _JSON.validate_json(stored)
    except ValidationError:
        return stored


def payload_response(row: Mapping[str, object], *, mask_tokens: bool) -> Mapping[str, object] | None:
    """None when the row stored neither a prompt nor a response, so the caller can look elsewhere.
    ``mask_tokens`` masks every token-shaped secret in both, as spend logs stored in Postgres are masked."""
    messages: Final = _decoded(row.get("messages"), mask_tokens=mask_tokens)
    response: Final = _decoded(row.get("response"), mask_tokens=mask_tokens)
    if messages in _NO_PAYLOAD and response in _NO_PAYLOAD:
        return None
    return {"messages": messages, "response": response, "proxy_server_request": None}


def _unavailable() -> ProxyException:
    return ProxyException(
        message=(
            "Could not read spend logs from ClickHouse. Check CLICKHOUSE_URL and that the spend_logs table is reachable"
        ),
        type="service_unavailable",
        param=None,
        code=status.HTTP_503_SERVICE_UNAVAILABLE,
    )


def _counted(counts: Sequence[Mapping[str, object]]) -> int | None:
    return _integer(counts[0].get("total")) if counts else 0


async def _both(first: Awaitable[_First], second: Awaitable[_Second]) -> tuple[_First, _Second]:
    """Both reads' answers. A read that fails cancels the other, which stops its statement in ClickHouse."""
    first_read, second_read = asyncio.ensure_future(first), asyncio.ensure_future(second)
    try:
        return await asyncio.gather(first_read, second_read)
    finally:
        first_read.cancel()
        second_read.cancel()


async def _read(
    request: SpendLogListRequest, storage: SpendLogReader | None, now: datetime | None
) -> tuple[Sequence[Mapping[str, object]], int]:
    """The request's page of rows and how many rows match it, counted no further than one past its cap."""
    if matches_nothing(request):
        return (), 0
    moment: Final = now or datetime.now(timezone.utc)
    spend_filter: Final = filter_params(request, moment)
    descending: Final = (request.sort_order or "desc").lower() != "asc"
    try:
        reader: Final = storage or process_storage()
        rows, counts = await _both(
            reader.list_spend_logs(
                SpendLogPage(
                    **spend_filter,
                    limit=request.page_size,
                    offset=(request.page - 1) * request.page_size,
                ),
                descending=descending,
            ),
            reader.count_spend_logs(SpendLogCount(**spend_filter, limit=request.count_cap + 1)),
        )
    except _STORAGE_ERRORS as error:
        verbose_proxy_logger.exception("Could not read spend logs from ClickHouse: %s", error)
        raise _unavailable() from error
    counted: Final = _counted(counts)
    if counted is None:
        raise _unavailable()
    return rows, counted


async def list_spend_logs(
    request: SpendLogListRequest, *, storage: SpendLogReader | None = None, now: datetime | None = None
) -> Mapping[str, object]:
    """One page of requests."""
    rows, counted = await _read(request, storage, now)
    return page_response(request, rows, counted)


async def session_spend_logs(
    session_id: str,
    *,
    page: int,
    page_size: int,
    count_cap: int,
    storage: SpendLogReader | None = None,
    now: datetime | None = None,
) -> Mapping[str, object]:
    """Every request of one session at any time, newest first, in the shape the session drawer pages through.
    ``total_is_capped`` says the session has more requests than ``total``, which stops at ``count_cap``."""
    rows, counted = await _read_session(
        session_id, page=page, page_size=page_size, count_cap=count_cap, storage=storage, now=now
    )
    total: Final = min(counted, count_cap)
    return {
        "data": [ui_row(row) for row in rows],
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": (total + page_size - 1) // page_size,
        "total_is_capped": counted > count_cap,
    }


async def _read_session(
    session_id: str, *, page: int, page_size: int, count_cap: int, storage: SpendLogReader | None, now: datetime | None
) -> tuple[Sequence[Mapping[str, object]], int]:
    """A page of the session's requests and how many it has, counted no further than one past ``count_cap``. A
    blank session names no stored request, so it reads nothing."""
    if session_id == "":
        return (), 0
    start_ms, end_ms = window_ms(None, None, now or datetime.now(timezone.utc))
    try:
        reader: Final = storage or process_storage()
        rows, counts = await _both(
            reader.list_session_spend_logs(
                SpendLogSessionRequests(
                    session_id=session_id,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    limit=page_size,
                    offset=(page - 1) * page_size,
                )
            ),
            reader.count_session_spend_logs(
                SpendLogSessionRequestCount(
                    session_id=session_id, start_ms=start_ms, end_ms=end_ms, limit=count_cap + 1
                )
            ),
        )
    except _STORAGE_ERRORS as error:
        verbose_proxy_logger.exception("Could not read the spend logs of a session from ClickHouse: %s", error)
        raise _unavailable() from error
    counted: Final = _counted(counts)
    if counted is None:
        raise _unavailable()
    return rows, counted


async def spend_log_payload(
    request_id: str,
    start: datetime | None,
    end: datetime | None,
    *,
    mask_tokens: bool,
    storage: SpendLogReader | None = None,
    now: datetime | None = None,
) -> Mapping[str, object] | None:
    """The stored prompt and response of one request, or None when ClickHouse has no such row or cannot answer."""
    start_ms, end_ms = window_ms(start, end, now or datetime.now(timezone.utc))
    try:
        rows: Final = await (storage or process_storage()).spend_log_payload(
            SpendLogLookup(request_id=request_id, start_ms=start_ms, end_ms=end_ms)
        )
    except _STORAGE_ERRORS as error:
        verbose_proxy_logger.exception("Could not read the spend log payload from ClickHouse: %s", error)
        return None
    return payload_response(rows[0], mask_tokens=mask_tokens) if rows else None
