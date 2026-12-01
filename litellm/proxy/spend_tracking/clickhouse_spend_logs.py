"""The Logs page read from the ClickHouse ``spend_logs`` table the ``clickhouse`` callback writes."""

import asyncio
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from functools import cache
from itertools import chain
from math import isfinite
from types import MappingProxyType
from typing import Final, Protocol

from fastapi import status
from pydantic import TypeAdapter, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.integrations.clickhouse.clickhouse_batch_logger import clickhouse_storage_from_env
from litellm.proxy._types import ProxyException
from litellm.rust_bridge.clickhouse import (
    SessionFilter,
    SpendLogCount,
    SpendLogFilter,
    SpendLogLookup,
    SpendLogPage,
    SpendLogSessionCount,
    SpendLogSessionLookup,
    SpendLogSessionPage,
)

SETTING: Final = "read_spend_logs_from_clickhouse"
_EPOCH: Final = datetime.fromtimestamp(0, tz=timezone.utc)
_JSON_OBJECT: Final = TypeAdapter(dict[str, object])
_JSON: Final = TypeAdapter(object)
_NAMES: Final = TypeAdapter(tuple[str, ...])
_QUOTED: Final = re.compile(r"'([^']*)'")
_STORAGE_ERRORS: Final = (ValueError, RuntimeError, OSError)
_DATETIME64_MS: Final = (-2_208_988_800_000, 10_413_791_999_999)
_INT64_MAX: Final = 2**63 - 1
_NO_PAYLOAD: Final[tuple[object, ...]] = (None, "", {}, [])
_CREDENTIAL_FILTER: Final[Mapping[bool | None, str]] = MappingProxyType({None: "", True: "true", False: "false"})
_SESSION_MODELS_LIMIT: Final = 10
_SESSION_COUNTS: Final = (
    "session_cache_hit_count",
    "session_llm_count",
    "session_agent_count",
    "session_total_prompt_tokens",
    "session_total_completion_tokens",
    "session_total_tokens",
)


class SpendLogReader(Protocol):
    async def list_spend_logs(self, params: SpendLogPage, *, descending: bool) -> Sequence[Mapping[str, object]]: ...

    async def count_spend_logs(self, params: SpendLogCount) -> Sequence[Mapping[str, object]]: ...

    async def list_spend_log_sessions(
        self, params: SpendLogSessionPage, *, descending: bool
    ) -> Sequence[Mapping[str, object]]: ...

    async def count_spend_log_sessions(self, params: SpendLogSessionCount) -> Sequence[Mapping[str, object]]: ...

    async def spend_log_session_totals(self, params: SpendLogSessionLookup) -> Sequence[Mapping[str, object]]: ...

    async def spend_log_payload(self, params: SpendLogLookup) -> Sequence[Mapping[str, object]]: ...


@cache
def process_storage() -> SpendLogReader:
    return clickhouse_storage_from_env()


@dataclass(frozen=True, slots=True, kw_only=True)
class SpendLogListRequest:
    """One page of spend logs for a proxy admin, as the Logs page or its session drawer asked for it."""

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
    session_exact: bool = False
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
    group_by_session: bool = False
    session_cursor: str | None = None


def quoted_literals(sql: str) -> tuple[str, ...]:
    """The string literals of a SQL list such as ``('a', 'b')``, so a ClickHouse read names the same values."""
    return tuple(_QUOTED.findall(sql))


def enabled(general_settings: Mapping[str, object]) -> bool:
    return general_settings.get(SETTING) is True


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
    """A blank ``request_id``, ``status_filter`` or exact session names a value no stored request has."""
    return "" in (request.request_id, request.status_filter) or (request.session_exact and request.session_id == "")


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
        session_exact=int(request.session_exact),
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
    if isinstance(value, str) and value.lstrip("-").isdigit():
        return int(value)
    return None


def _number(value: object) -> float:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0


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


def session_cursor(value: str | None) -> tuple[int, str, str] | None:
    """The ``(last activity in unix ms, api key, session key)`` a ``next_session_cursor`` names, or None for any
    other text, which pages by number instead."""
    if value is None:
        return None
    last_activity, _, rest = value.partition("|")
    api_key, separator, session_key = rest.partition("|")
    last_activity_ms: Final = _integer(last_activity)
    if not separator or not session_key or last_activity_ms is None:
        return None
    return (last_activity_ms, api_key, session_key) if abs(last_activity_ms) <= _INT64_MAX else None


def pages_by_cursor(request: SpendLogListRequest) -> bool:
    """Sessions in their default order are paged after the last one shown. Any other sort, or a lookup of one
    request, is paged by number."""
    return request.sort_by == "startTime" and request.request_id is None


def _session_pair(row: Mapping[str, object]) -> tuple[str, str]:
    return str(row.get("session_id") or ""), str(row.get("api_key") or "")


def session_row(row: Mapping[str, object], totals: Mapping[str, object] | None) -> Mapping[str, object]:
    """The request that represents a session, with what every request of the session adds up to. A request with no
    session, or whose session has no totals, counts as one."""
    if totals is None:
        return ui_row(row)
    names: Final = _NAMES.validate_python(totals.get("session_models") or ())
    tool_calls: Final = _integer(totals.get("mcp_tool_call_count")) or 0
    return {
        **ui_row(row),
        "session_total_count": _integer(totals.get("session_total_count")) or 0,
        "session_total_spend": _number(totals.get("session_total_spend")),
        "session_total_duration_ms": _integer(totals.get("session_total_duration_ms")) or 0,
        **(
            {"mcp_tool_call_count": tool_calls, "mcp_tool_call_spend": _number(totals.get("mcp_tool_call_spend"))}
            if tool_calls
            else {}
        ),
        **{name: _integer(totals.get(name)) or 0 for name in _SESSION_COUNTS},
        "session_models": list(names[:_SESSION_MODELS_LIMIT]),
        "session_models_truncated": len(names) > _SESSION_MODELS_LIMIT,
    }


def session_page_response(
    request: SpendLogListRequest,
    rows: Sequence[Mapping[str, object]],
    counted: int,
    totals: Sequence[Mapping[str, object]],
) -> Mapping[str, object]:
    """``rows`` is one request per session, read one past the page to tell whether another page follows.
    ``counted`` is the number of matching sessions, counted no further than one past ``request.count_cap``."""
    shown: Final = rows[: request.page_size]
    has_more: Final = len(rows) > request.page_size
    final: Final = shown[-1] if has_more and shown else None
    totals_by_session: Final = {_session_pair(total): total for total in totals}
    total_is_capped: Final = counted > request.count_cap
    total: Final = min(counted, request.count_cap)
    return {
        "data": [session_row(row, totals_by_session.get(_session_pair(row))) for row in shown],
        "total": total,
        "page": request.page,
        "page_size": request.page_size,
        "total_pages": (total + request.page_size - 1) // request.page_size,
        "total_is_capped": total_is_capped,
        **(
            {
                "next_session_cursor": (
                    f"{_integer(final.get('last_activity_ms'))}|{final.get('api_key')}"
                    f"|{final.get('session_id') or final.get('request_id')}"
                    if final
                    else None
                ),
                "has_more": has_more,
            }
            if pages_by_cursor(request)
            else {}
        ),
    }


def _decoded(value: object) -> object:
    if not isinstance(value, str):
        return value
    try:
        return _JSON.validate_json(value)
    except ValidationError:
        return value


def payload_response(row: Mapping[str, object]) -> Mapping[str, object] | None:
    """None when the row stored neither a prompt nor a response, so the caller can look elsewhere."""
    messages: Final = _decoded(row.get("messages"))
    response: Final = _decoded(row.get("response"))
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


async def _read(
    request: SpendLogListRequest, storage: SpendLogReader | None, now: datetime | None
) -> tuple[Sequence[Mapping[str, object]], int]:
    """The request's page of rows and how many rows match it, counted no further than one past its cap."""
    if matches_nothing(request):
        return (), 0
    spend_filter: Final = filter_params(request, now or datetime.now(timezone.utc))
    try:
        reader: Final = storage or process_storage()
        rows, counts = await asyncio.gather(
            reader.list_spend_logs(
                SpendLogPage(**spend_filter, limit=request.page_size, offset=(request.page - 1) * request.page_size),
                descending=(request.sort_order or "desc").lower() != "asc",
            ),
            reader.count_spend_logs(SpendLogCount(**spend_filter, limit=request.count_cap + 1)),
        )
        counted: Final = _integer(counts[0].get("total")) if counts else 0
    except _STORAGE_ERRORS as error:
        verbose_proxy_logger.exception("Could not read spend logs from ClickHouse: %s", error)
        raise _unavailable() from error
    if counted is None:
        raise _unavailable()
    return rows, counted


def session_filter(request: SpendLogListRequest, now: datetime) -> SessionFilter:
    """The request's filter for a page of sessions: ``status_filter`` names the outcome of a session, read from
    the request that represents it, so it is not asked of each request."""
    return SessionFilter(
        **filter_params(replace(request, status_filter=None), now),
        session_status=request.status_filter or "",
        agent_call_types=tuple(request.span_call_types.get("agent", ())),
        mcp_call_types=tuple(request.span_call_types.get("mcp", ())),
    )


async def _read_sessions(
    request: SpendLogListRequest, storage: SpendLogReader | None, now: datetime | None
) -> tuple[Sequence[Mapping[str, object]], int, Sequence[Mapping[str, object]]]:
    """One request per session, read one past the page, how many sessions match, counted no further than one past
    the request's cap, and the totals of the page's sessions."""
    if matches_nothing(request):
        return (), 0, ()
    sessions: Final = session_filter(request, now or datetime.now(timezone.utc))
    cursor: Final = session_cursor(request.session_cursor) if pages_by_cursor(request) else None
    last_activity_ms, cursor_api_key, cursor_session = cursor or (0, "", "")
    try:
        reader: Final = storage or process_storage()
        rows, counts = await asyncio.gather(
            reader.list_spend_log_sessions(
                SpendLogSessionPage(
                    **sessions,
                    has_cursor=int(cursor is not None),
                    cursor_ms=last_activity_ms,
                    cursor_session=cursor_session,
                    cursor_api_key=cursor_api_key,
                    limit=request.page_size + 1,
                    offset=0 if cursor else (request.page - 1) * request.page_size,
                ),
                descending=(request.sort_order or "desc").lower() != "asc",
            ),
            reader.count_spend_log_sessions(SpendLogSessionCount(**sessions, limit=request.count_cap + 1)),
        )
        named: Final = tuple(_session_pair(row) for row in rows[: request.page_size] if row.get("session_id"))
        totals: Final = (
            await reader.spend_log_session_totals(
                SpendLogSessionLookup(
                    session_ids=tuple(session_id for session_id, _ in named),
                    api_keys=tuple(api_key for _, api_key in named),
                    agent_call_types=sessions["agent_call_types"],
                    mcp_call_types=sessions["mcp_call_types"],
                )
            )
            if named
            else ()
        )
        counted: Final = _integer(counts[0].get("total")) if counts else 0
    except _STORAGE_ERRORS as error:
        verbose_proxy_logger.exception("Could not read spend log sessions from ClickHouse: %s", error)
        raise _unavailable() from error
    if counted is None:
        raise _unavailable()
    return rows, counted, totals


async def list_spend_logs(
    request: SpendLogListRequest, *, storage: SpendLogReader | None = None, now: datetime | None = None
) -> Mapping[str, object]:
    """One page of requests, or with ``group_by_session`` one page of sessions, each shown by one request."""
    if request.group_by_session:
        session_rows, session_count, totals = await _read_sessions(request, storage, now)
        return session_page_response(request, session_rows, session_count, totals)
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
    """Every request of one session at any time, newest first, in the shape the session drawer pages through."""
    request: Final = SpendLogListRequest(
        session_id=session_id, session_exact=True, page=page, page_size=page_size, count_cap=count_cap
    )
    rows, counted = await _read(request, storage, now)
    total: Final = min(counted, count_cap)
    return {
        "data": [ui_row(row) for row in rows],
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": (total + page_size - 1) // page_size,
    }


async def spend_log_payload(
    request_id: str,
    start: datetime | None,
    end: datetime | None,
    *,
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
    return payload_response(rows[0]) if rows else None
