import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict

from litellm.constants import DEFAULT_AGENT_TRACING_RETENTION_DAYS, DEFAULT_CLICKHOUSE_DATABASE
from litellm.rust_bridge import _rust


class SpendLogFilter(TypedDict):
    """The Logs page filter. An unset filter is sent with its ``has_*`` flag at 0, or as ``""`` or ``()`` where it has none."""

    start_ms: ReadOnly[int]
    end_ms: ReadOnly[int]
    has_api_key: ReadOnly[int]
    api_key: ReadOnly[str]
    has_team_id: ReadOnly[int]
    team_id: ReadOnly[str]
    has_user_id: ReadOnly[int]
    user_id: ReadOnly[str]
    request_id: ReadOnly[str]
    has_model: ReadOnly[int]
    model: ReadOnly[str]
    has_model_id: ReadOnly[int]
    model_id: ReadOnly[str]
    has_model_group: ReadOnly[int]
    model_group: ReadOnly[str]
    has_end_user: ReadOnly[int]
    end_user: ReadOnly[str]
    has_key_alias: ReadOnly[int]
    key_alias: ReadOnly[str]
    session_id: ReadOnly[str]
    status: ReadOnly[str]
    cache_hit: ReadOnly[str]
    has_error_message: ReadOnly[int]
    error_message: ReadOnly[str]
    has_min_spend: ReadOnly[int]
    min_spend: ReadOnly[float]
    has_max_spend: ReadOnly[int]
    max_spend: ReadOnly[float]
    excluded_api_keys: ReadOnly[Sequence[str]]
    span_call_types: ReadOnly[Sequence[str]]
    span_excluded: ReadOnly[int]
    has_search: ReadOnly[int]
    search: ReadOnly[str]
    search_all_time: ReadOnly[int]
    used_client_oauth_token: ReadOnly[str]
    sort_by: ReadOnly[str]


class SpendLogPage(SpendLogFilter):
    limit: ReadOnly[int]
    offset: ReadOnly[int]


class SpendLogCount(SpendLogFilter):
    limit: ReadOnly[int]


class SessionFilter(SpendLogFilter):
    """A page of sessions keeps a session by the status of the request that represents it, so ``status`` stays ``""``."""

    session_status: ReadOnly[str]
    agent_call_types: ReadOnly[Sequence[str]]
    mcp_call_types: ReadOnly[Sequence[str]]


class SpendLogSessionPage(SessionFilter):
    has_cursor: ReadOnly[int]
    cursor_ms: ReadOnly[int]
    cursor_session: ReadOnly[str]
    cursor_api_key: ReadOnly[str]
    limit: ReadOnly[int]
    offset: ReadOnly[int]


class SpendLogSessionCount(SessionFilter):
    limit: ReadOnly[int]


class SpendLogPickedSessions(SessionFilter):
    """The sessions to read whole: ``picked_sessions[i]`` under the key ``picked_api_keys[i]``. ``picked_requests``
    names the ones that hold requests without a ``session_id``, by ``request_id``."""

    picked_sessions: ReadOnly[Sequence[str]]
    picked_api_keys: ReadOnly[Sequence[str]]
    picked_requests: ReadOnly[Sequence[str]]


class SpendLogSessionRequests(TypedDict):
    """The requests of one session inside an inclusive window, newest first."""

    session_id: ReadOnly[str]
    start_ms: ReadOnly[int]
    end_ms: ReadOnly[int]
    limit: ReadOnly[int]
    offset: ReadOnly[int]


class SpendLogSessionRequestCount(TypedDict):
    session_id: ReadOnly[str]
    start_ms: ReadOnly[int]
    end_ms: ReadOnly[int]
    limit: ReadOnly[int]


class SpendLogLookup(TypedDict):
    request_id: ReadOnly[str]
    start_ms: ReadOnly[int]
    end_ms: ReadOnly[int]


class _Rows(TypedDict):
    data: ReadOnly[Sequence[Mapping[str, object]]]


_ROWS: Final = TypeAdapter(_Rows)


@dataclass(frozen=True, slots=True, repr=False)
class SpendStorageConfig:
    url: str
    database: str = DEFAULT_CLICKHOUSE_DATABASE
    retention_days: int = DEFAULT_AGENT_TRACING_RETENTION_DAYS


def spend_storage_config(environ: Mapping[str, str] = os.environ) -> SpendStorageConfig:
    url: Final = environ.get("CLICKHOUSE_URL")
    if not url:
        raise ValueError("CLICKHOUSE_URL is required")
    value: Final = environ.get("AGENT_TRACING_RETENTION_DAYS", str(DEFAULT_AGENT_TRACING_RETENTION_DAYS))
    try:
        retention: Final = int(value)
    except ValueError as error:
        raise ValueError("AGENT_TRACING_RETENTION_DAYS must be a positive integer") from error
    if not 0 < retention <= 2**32 - 1:
        raise ValueError("AGENT_TRACING_RETENTION_DAYS must be a positive integer")
    return SpendStorageConfig(url, environ.get("CLICKHOUSE_DATABASE", DEFAULT_CLICKHOUSE_DATABASE), retention)


class ClickHouseSpendStorage:
    def __init__(self, config: SpendStorageConfig) -> None:
        self._native: Final = _rust.RustClickHouseSpendStorage(
            _rust.ClickHouseSpendConfig(config.database, config.url, config.retention_days)
        )

    async def ensure_schema(self) -> None:
        await self._native.ensure_schema()

    async def insert_rows(self, table: str, rows: Sequence[Mapping[str, object]]) -> None:
        if table != "spend_logs":
            raise ValueError("The ClickHouse spend writer only accepts spend_logs")
        await self._native.insert_rows(rows)

    async def list_spend_logs(self, params: SpendLogPage, *, descending: bool) -> Sequence[Mapping[str, object]]:
        return _ROWS.validate_json(await self._native.list_spend_logs(params, descending))["data"]

    async def count_spend_logs(self, params: SpendLogCount) -> Sequence[Mapping[str, object]]:
        return _ROWS.validate_json(await self._native.count_spend_logs(params))["data"]

    async def list_spend_log_sessions(
        self, params: SpendLogSessionPage, *, descending: bool
    ) -> Sequence[Mapping[str, object]]:
        return _ROWS.validate_json(await self._native.list_spend_log_sessions(params, descending))["data"]

    async def list_picked_spend_log_sessions(self, params: SpendLogPickedSessions) -> Sequence[Mapping[str, object]]:
        return _ROWS.validate_json(await self._native.list_picked_spend_log_sessions(params))["data"]

    async def count_spend_log_sessions(self, params: SpendLogSessionCount) -> Sequence[Mapping[str, object]]:
        return _ROWS.validate_json(await self._native.count_spend_log_sessions(params))["data"]

    async def list_session_spend_logs(self, params: SpendLogSessionRequests) -> Sequence[Mapping[str, object]]:
        return _ROWS.validate_json(await self._native.list_session_spend_logs(params))["data"]

    async def count_session_spend_logs(self, params: SpendLogSessionRequestCount) -> Sequence[Mapping[str, object]]:
        return _ROWS.validate_json(await self._native.count_session_spend_logs(params))["data"]

    async def spend_log_payload(self, params: SpendLogLookup) -> Sequence[Mapping[str, object]]:
        return _ROWS.validate_json(await self._native.spend_log_payload(params))["data"]
