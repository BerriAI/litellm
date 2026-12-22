"""The Logs page read from the ClickHouse ``spend_logs`` table the ``clickhouse`` callback writes."""

import asyncio
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from functools import cache
from itertools import accumulate, chain
from math import ceil, isfinite, log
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
    SessionFilter,
    SpendLogCount,
    SpendLogFilter,
    SpendLogLookup,
    SpendLogPage,
    SpendLogPickedSessions,
    SpendLogSessionCount,
    SpendLogSessionPage,
    SpendLogSessionRequestCount,
    SpendLogSessionRequests,
)

SETTING: Final = "read_spend_logs_from_clickhouse"
_TOKEN_MASKING_SETTING: Final = "redact_tokens_in_spend_logs"
_EPOCH: Final = datetime.fromtimestamp(0, tz=timezone.utc)
_JSON_OBJECT: Final = TypeAdapter(dict[str, object])
_JSON: Final = TypeAdapter(object)
_NAMES: Final = TypeAdapter(tuple[str, ...])
_QUOTED: Final = re.compile(r"'([^']*)'")
_DECIMAL: Final = re.compile(r"-?[0-9]+")
_STORAGE_ERRORS: Final = (ValueError, RuntimeError, OSError, asyncio.TimeoutError)
_STATEMENT_SECONDS: Final = 15.0
_SLICING_SECONDS: Final = 1.0
_READ_BUDGET_SECONDS: Final = _SLICING_SECONDS + 2 * _STATEMENT_SECONDS + 1.0
_FIRST_SLICE_MS: Final = 60_000
_SLICE_GROWTH: Final = 4
_SLICE_GROWTHS: Final = 7
_SLICE_MARGIN: Final = 2
_PICKED_BYTES: Final = 96 * 1024
_ESCAPED: Final = ("\\", "'", "\t", "\n", "\r", "\0")
_Read = TypeVar("_Read")
_DATETIME64_MS: Final = (-2_208_988_800_000, 10_413_791_999_999)
_INT64_MAX: Final = 2**63 - 1
_SESSION_TOTALS: Final = (
    "session_total_count",
    "session_total_spend",
    "session_total_duration_ms",
    "mcp_tool_call_count",
    "mcp_tool_call_spend",
    "session_cache_hit_count",
    "session_llm_count",
    "session_agent_count",
    "session_total_prompt_tokens",
    "session_total_completion_tokens",
    "session_total_tokens",
    "session_models",
)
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
_First = TypeVar("_First")
_Second = TypeVar("_Second")


class SpendLogReader(Protocol):
    async def list_spend_logs(self, params: SpendLogPage, *, descending: bool) -> Sequence[Mapping[str, object]]: ...

    async def count_spend_logs(self, params: SpendLogCount) -> Sequence[Mapping[str, object]]: ...

    async def list_spend_log_sessions(
        self, params: SpendLogSessionPage, *, descending: bool
    ) -> Sequence[Mapping[str, object]]: ...

    async def list_picked_spend_log_sessions(
        self, params: SpendLogPickedSessions
    ) -> Sequence[Mapping[str, object]]: ...

    async def count_spend_log_sessions(self, params: SpendLogSessionCount) -> Sequence[Mapping[str, object]]: ...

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
    group_by_session: bool = False
    session_cursor: str | None = None
    session_totals: bool = False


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
        "data": [session_row(row) if "session_total_count" in row else ui_row(row) for row in rows],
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


def session_row(row: Mapping[str, object]) -> Mapping[str, object]:
    """The request that represents a session, with what the session's requests inside the window and the filter
    add up to. A request with no session counts as one."""
    if not row.get("session_id"):
        return ui_row(row)
    names: Final = _NAMES.validate_python(row.get("session_models") or ())
    tool_calls: Final = _integer(row.get("mcp_tool_call_count")) or 0
    return {
        **ui_row(row),
        "session_total_count": _integer(row.get("session_total_count")) or 0,
        "session_total_spend": _number(row.get("session_total_spend")),
        "session_total_duration_ms": _integer(row.get("session_total_duration_ms")) or 0,
        **(
            {"mcp_tool_call_count": tool_calls, "mcp_tool_call_spend": _number(row.get("mcp_tool_call_spend"))}
            if tool_calls
            else {}
        ),
        **{name: _integer(row.get(name)) or 0 for name in _SESSION_COUNTS},
        "session_models": list(names[:_SESSION_MODELS_LIMIT]),
        "session_models_truncated": len(names) > _SESSION_MODELS_LIMIT,
    }


@dataclass(frozen=True, slots=True)
class SessionPage:
    """``picks`` are the sessions picked for the page, one past it to tell whether another page follows. ``rows``
    are those on the page read whole, one request per session, in the order picked."""

    picks: Sequence[Mapping[str, object]]
    rows: Sequence[Mapping[str, object]]


def session_page_response(request: SpendLogListRequest, page: SessionPage, counted: int) -> Mapping[str, object]:
    """``counted`` is the number of matching sessions, counted no further than one past ``request.count_cap``."""
    has_more: Final = len(page.picks) > request.page_size
    final: Final = page.picks[request.page_size - 1] if has_more else None
    total_is_capped: Final = counted > request.count_cap
    total: Final = min(counted, request.count_cap)
    return {
        "data": [session_row(row) for row in page.rows],
        "total": total,
        "page": request.page,
        "page_size": request.page_size,
        "total_pages": (total + request.page_size - 1) // request.page_size,
        "total_is_capped": total_is_capped,
        **(
            {
                "next_session_cursor": (
                    f"{_integer(final.get('last_activity_ms'))}|{final.get('session_api_key')}"
                    f"|{final.get('session_key')}"
                    if final
                    else None
                ),
                "has_more": has_more,
            }
            if pages_by_cursor(request)
            else {}
        ),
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


def reads_in_slices(request: SpendLogListRequest) -> bool:
    """A page in start time order and a capped count are settled by the part of the window nearest the page, so
    they are read from that part first. A lookup of one request at any time reads the whole window at once."""
    return (
        request.start is not None
        and request.request_id is None
        and not (request.search is not None and request.search_all_time)
    )


def slices(start_ms: int, end_ms: int, reach_ms: int, *, newest_first: bool) -> tuple[tuple[int, int], ...]:
    """
    The inclusive windows a read grows through: each four times as wide as the one before, the last the whole
    ``(start_ms, end_ms)``. Newest first they end at ``end_ms`` and are measured back from ``reach_ms``, the
    newest moment the read expects a row at. Oldest first they start at ``start_ms``.
    """
    span: Final = reach_ms - start_ms
    growths: Final = next(
        (count for count in range(_SLICE_GROWTHS, 0, -1) if span // _SLICE_GROWTH**count >= _FIRST_SLICE_MS), 0
    )
    widths: Final = (span // _SLICE_GROWTH**count for count in range(growths, 0, -1))
    return (
        *((reach_ms - width, end_ms) if newest_first else (start_ms, start_ms + width) for width in widths),
        (start_ms, end_ms),
    )


def _within(request: SpendLogListRequest, start_ms: int, end_ms: int) -> SpendLogListRequest:
    return replace(
        request, start=_EPOCH + timedelta(milliseconds=start_ms), end=_EPOCH + timedelta(milliseconds=end_ms)
    )


def _sized(windows: int, held: float) -> int:
    """Which window to read after the first held ``held`` of what the read looks for: the narrowest one expected
    to hold twice that, or the last when the first held nothing to size from."""
    return min(windows - 1, ceil(log(_SLICE_MARGIN / held, _SLICE_GROWTH))) if held > 0 else windows - 1


async def _sliced(
    windows: Sequence[tuple[int, int]],
    read: Callable[[int, int], Awaitable[_Read]],
    held: Callable[[_Read], float],
) -> tuple[_Read] | tuple[()]:
    """What ``read`` returns for a window short of the last that holds all it looks for, in at most two reads:
    the first window, then the one sized from the share the first held. Empty when neither holds it all."""
    found: Final = await read(*windows[0])
    share: Final = held(found)
    if share >= 1:
        return (found,)
    sized: Final = _sized(len(windows), share)
    if sized == len(windows) - 1:
        return ()
    again: Final = await read(*windows[sized])
    return (again,) if held(again) >= 1 else ()


async def _grown(
    windows: Sequence[tuple[int, int]],
    read: Callable[[int, int], Awaitable[_Read]],
    held: Callable[[_Read], float],
) -> _Read:
    """What ``read`` returns for the first window that holds all it looks for, in at most three reads however
    long the window is. The windows short of the last exist to answer sooner than the last would, so when they
    have not answered within ``_SLICING_SECONDS`` the last window is read beside them, and the first read to
    answer in full is the answer. Reads still running then are cancelled, which stops their statements."""
    if len(windows) == 1:
        return await read(*windows[0])
    sliced: Final = asyncio.ensure_future(_sliced(windows, read, held))
    try:
        answered, _ = await asyncio.wait((sliced,), timeout=_SLICING_SECONDS)
        if not answered:
            return await _first_in_full(sliced, asyncio.ensure_future(read(*windows[-1])))
        settled: Final = sliced.result()
        return settled[0] if settled else await read(*windows[-1])
    finally:
        sliced.cancel()


async def _first_in_full(sliced: asyncio.Future[tuple[_Read] | tuple[()]], whole: asyncio.Future[_Read]) -> _Read:
    """The first full answer of the slices and the whole window. A read that fails or that does not hold all it
    looks for leaves the answer to the other, and the whole window's error is raised when neither answers."""
    try:
        await asyncio.wait((sliced, whole), return_when=asyncio.FIRST_COMPLETED)
        if whole.done() and whole.exception() is None:
            return whole.result()
        if not sliced.done() and whole.done():
            await asyncio.wait((sliced,))
        settled: Final = sliced.result() if sliced.exception() is None else ()
        return settled[0] if settled else await whole
    finally:
        whole.cancel()


def _share_of_page(found: int, skipped: int, wanted: int) -> float:
    """How much of the rows a page needs a window held, the rows before the page included. A window that held
    none of the page says nothing about how many rows it has."""
    return (skipped + found) / (skipped + wanted) if found else 0.0


def _share_of_cap(total: int | None, cap: int) -> float:
    return 1.0 if total is None else total / (cap + 1)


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
    start_ms, end_ms = spend_filter["start_ms"], spend_filter["end_ms"]
    reach_ms: Final = min(end_ms, _unix_ms(moment))
    whole: Final = ((start_ms, end_ms),)
    sliced: Final = reads_in_slices(request)

    async def page(slice_start_ms: int, slice_end_ms: int) -> Sequence[Mapping[str, object]]:
        return await reader.list_spend_logs(
            SpendLogPage(
                **filter_params(_within(request, slice_start_ms, slice_end_ms), moment),
                limit=request.page_size,
                offset=(request.page - 1) * request.page_size,
            ),
            descending=descending,
        )

    async def count(slice_start_ms: int, slice_end_ms: int) -> int | None:
        return _counted(
            await reader.count_spend_logs(
                SpendLogCount(
                    **filter_params(_within(request, slice_start_ms, slice_end_ms), moment),
                    limit=request.count_cap + 1,
                )
            )
        )

    async def page_with_totals() -> Sequence[Mapping[str, object]]:
        found: Final = await _grown(
            slices(start_ms, end_ms, reach_ms, newest_first=descending)
            if sliced and request.sort_by == "startTime"
            else whole,
            page,
            lambda found: _share_of_page(len(found), (request.page - 1) * request.page_size, request.page_size),
        )
        if not request.session_totals:
            return found
        return await _with_session_totals(reader, session_filter(_session_scope(request), moment), found)

    try:
        reader: Final = storage or process_storage()
        rows, counted = await asyncio.wait_for(
            _both(
                page_with_totals(),
                _grown(
                    slices(start_ms, end_ms, reach_ms, newest_first=True) if sliced else whole,
                    count,
                    lambda total: _share_of_cap(total, request.count_cap),
                ),
            ),
            _READ_BUDGET_SECONDS,
        )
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


def _session_pair(row: Mapping[str, object]) -> tuple[str, str]:
    return str(row.get("session_id") or row.get("request_id")), str(row.get("api_key"))


def _filled(run: tuple[int, int], size: int) -> tuple[int, int]:
    """The run a name of ``size`` bytes goes in, and how full that run is with it."""
    number, filled = run
    return (number, filled + size) if filled + size <= _PICKED_BYTES else (number + 1, size)


def _sent_bytes(name: str) -> int:
    """How many bytes ``name`` takes in an array parameter: quoted, with a backslash before each character
    ClickHouse escapes, and a comma."""
    return len(name.encode()) + sum(name.count(character) for character in _ESCAPED) + 3


def _batches(pairs: Sequence[tuple[str, str]]) -> tuple[Sequence[tuple[str, str]], ...]:
    """``pairs`` cut into runs whose sessions and whose keys each take at most ``_PICKED_BYTES`` as sent, so
    ClickHouse takes each as one form field. A pair that cannot fit a field alone cannot be read by name, so it
    is left out."""
    fitting: Final = tuple(pair for pair in pairs if _sent_bytes(pair[0]) + _sent_bytes(pair[1]) <= _PICKED_BYTES)
    sizes: Final = (_sent_bytes(session) + _sent_bytes(key) for session, key in fitting)
    runs: Final = tuple(number for number, _ in accumulate(sizes, _filled, initial=(0, 0)))[1:]
    return tuple(
        tuple(pair for pair, run in zip(fitting, runs, strict=True) if run == number) for number in dict.fromkeys(runs)
    )


async def _picked_sessions(
    reader: SpendLogReader,
    sessions: SessionFilter,
    pairs: Sequence[tuple[str, str]],
    requests: frozenset[str] = frozenset(),
) -> Sequence[Mapping[str, object]]:
    """The named ``(session, api key)`` sessions read whole over the window of ``sessions``, in the order named.
    ``requests`` are the names that hold requests without a ``session_id``. ``session_total_count`` counts every
    request of a session inside the window, and every other total adds up the requests the filter keeps. A
    session with no such request left is left out."""
    runs: Final = _batches(pairs)
    if sum(map(len, runs)) < len(pairs):
        verbose_proxy_logger.warning("A session id too long to read from ClickHouse by name was left off the Logs page")
    batches: Final = tuple(
        asyncio.ensure_future(
            reader.list_picked_spend_log_sessions(
                SpendLogPickedSessions(
                    **sessions,
                    picked_sessions=tuple(session for session, _ in run),
                    picked_api_keys=tuple(api_key for _, api_key in run),
                    picked_requests=tuple(dict.fromkeys(session for session, _ in run if session in requests)),
                )
            )
        )
        for run in runs
    )
    try:
        read: Final = await asyncio.gather(*batches)
    finally:
        for batch in batches:
            batch.cancel()
    by_pair: Final = {_session_pair(row): row for row in chain.from_iterable(read)}
    return tuple(by_pair[pair] for pair in pairs if pair in by_pair)


def _window_alone(request: SpendLogListRequest) -> SpendLogListRequest:
    """The request without the filters that keep some requests of a session and drop others."""
    return SpendLogListRequest(
        page=request.page,
        page_size=request.page_size,
        count_cap=request.count_cap,
        start=request.start,
        end=request.end,
        status_filter=request.status_filter,
        span_call_types=request.span_call_types,
        sort_by=request.sort_by,
    )


def _session_scope(request: SpendLogListRequest) -> SpendLogListRequest:
    """Where the session of a request on a page of requests is totalled: the page's window with no other filter,
    or all time for a search that finds a request outside the window."""
    all_time: Final = request.search is not None and request.search_all_time
    return replace(
        _window_alone(request),
        status_filter=None,
        start=None if all_time else request.start,
        end=None if all_time else request.end,
    )


async def _with_session_totals(
    reader: SpendLogReader, scope: SessionFilter, rows: Sequence[Mapping[str, object]]
) -> Sequence[Mapping[str, object]]:
    """Each request that belongs to a session with the totals of that session, which the Postgres Logs page adds to
    every page of requests. A request without a session, or whose session is gone, is left as it is."""
    pairs: Final = tuple(dict.fromkeys(_session_pair(row) for row in rows if row.get("session_id")))
    if not pairs:
        return rows
    whole: Final = await _picked_sessions(reader, scope, pairs)
    totals: Final = {_session_pair(row): {name: row.get(name) for name in _SESSION_TOTALS} for row in whole}
    return tuple({**row, **totals.get(_session_pair(row), {})} if row.get("session_id") else row for row in rows)


def _pick_pair(pick: Mapping[str, object]) -> tuple[str, str]:
    return str(pick.get("session_key")), str(pick.get("session_api_key"))


async def _read_sessions(
    request: SpendLogListRequest, storage: SpendLogReader | None, now: datetime | None
) -> tuple[SessionPage, int]:
    """The page's sessions, picked one past the page, the ones on the page read whole, and how many sessions match,
    counted no further than one past the request's cap.

    Newest first, the sessions with a request in the newest part of the window are the first sessions of the
    whole window, so the page is picked from that part and its sessions are then read whole over the whole
    window. A session's outcome and an oldest-first order need every request of every session, so those
    are picked from the whole window at once.

    The totals add up the requests the filter keeps. ``session_total_count`` counts every request of the
    session inside the window, so a filter that keeps one request of a session still shows a session."""
    if matches_nothing(request):
        return SessionPage(picks=(), rows=()), 0
    moment: Final = now or datetime.now(timezone.utc)
    sessions: Final = session_filter(request, moment)
    cursor: Final = session_cursor(request.session_cursor) if pages_by_cursor(request) else None
    last_activity_ms, cursor_api_key, cursor_session = cursor or (0, "", "")
    descending: Final = (request.sort_order or "desc").lower() != "asc"
    start_ms, end_ms = sessions["start_ms"], sessions["end_ms"]
    reach_ms: Final = min(end_ms, _unix_ms(moment))
    whole: Final = ((start_ms, end_ms),)
    sliced: Final = reads_in_slices(request) and request.status_filter is None

    async def pick(slice_start_ms: int, slice_end_ms: int) -> Sequence[Mapping[str, object]]:
        return await reader.list_spend_log_sessions(
            SpendLogSessionPage(
                **session_filter(_within(request, slice_start_ms, slice_end_ms), moment),
                has_cursor=int(cursor is not None),
                cursor_ms=last_activity_ms,
                cursor_session=cursor_session,
                cursor_api_key=cursor_api_key,
                limit=request.page_size + 1,
                offset=0 if cursor else (request.page - 1) * request.page_size,
            ),
            descending=descending,
        )

    async def page() -> SessionPage:
        picks: Final = await _grown(
            slices(start_ms, end_ms, min(reach_ms, last_activity_ms) if cursor else reach_ms, newest_first=True)
            if sliced and descending and pages_by_cursor(request)
            else whole,
            pick,
            lambda found: _share_of_page(
                len(found), 0 if cursor else (request.page - 1) * request.page_size, request.page_size + 1
            ),
        )
        shown: Final = picks[: request.page_size]
        blank: Final = frozenset(str(found.get("session_key")) for found in shown if _integer(found.get("blank")))
        return SessionPage(
            picks=picks, rows=await _picked_sessions(reader, sessions, tuple(map(_pick_pair, shown)), blank)
        )

    async def count(slice_start_ms: int, slice_end_ms: int) -> int | None:
        return _counted(
            await reader.count_spend_log_sessions(
                SpendLogSessionCount(
                    **session_filter(_within(request, slice_start_ms, slice_end_ms), moment),
                    limit=request.count_cap + 1,
                )
            )
        )

    try:
        reader: Final = storage or process_storage()
        picked, counted = await asyncio.wait_for(
            _both(
                page(),
                _grown(
                    slices(start_ms, end_ms, reach_ms, newest_first=True) if sliced else whole,
                    count,
                    lambda total: _share_of_cap(total, request.count_cap),
                ),
            ),
            _READ_BUDGET_SECONDS,
        )
    except _STORAGE_ERRORS as error:
        verbose_proxy_logger.exception("Could not read spend log sessions from ClickHouse: %s", error)
        raise _unavailable() from error
    if counted is None:
        raise _unavailable()
    return picked, counted


async def list_spend_logs(
    request: SpendLogListRequest, *, storage: SpendLogReader | None = None, now: datetime | None = None
) -> Mapping[str, object]:
    """One page of requests, or with ``group_by_session`` one page of sessions, each shown by one request."""
    if request.group_by_session:
        session_page, session_count = await _read_sessions(request, storage, now)
        return session_page_response(request, session_page, session_count)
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
