import asyncio
import json
import logging
import random
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Final
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

import litellm
import litellm.proxy.proxy_server as ps
from litellm.proxy._types import LitellmUserRoles, ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.authorization_dependencies import get_log_team_lookup
from litellm.proxy.proxy_server import app
from litellm.proxy.spend_tracking import clickhouse_spend_logs, spend_management_endpoints
from litellm.proxy.spend_tracking.clickhouse_spend_logs import (
    SpendLogListRequest,
    list_spend_logs,
    slices,
    ui_row,
    window_ms,
)
from litellm.proxy.spend_tracking.spend_management_endpoints import (
    _INTERNAL_HEALTH_CHECK_API_KEYS,
    SPEND_LOGS_PAGINATION_COUNT_CAP,
)
from tests.unit.proxy.db.fake_prisma_engine import ReadTargetOf

_START_MS: Final = 1_700_000_000_123
_WRITTEN_AT_MS: Final = 1_797_000_000_000
_WINDOW: Final = {"start_date": "2023-11-14 23:57:00", "end_date": "2023-11-15 00:00:00"}
_WINDOW_MS: Final = {"start_ms": 1_700_006_220_000, "end_ms": 1_700_006_400_000}
_FLAGGED_FILTERS: Final = (
    "api_key",
    "team_id",
    "user_id",
    "model",
    "model_id",
    "model_group",
    "end_user",
    "key_alias",
    "error_message",
)
_UNSET_FILTER: Final[Mapping[str, object]] = {
    **{f"has_{name}": 0 for name in _FLAGGED_FILTERS},
    "api_key": "",
    "team_id": "",
    "user_id": "",
    "request_id": "",
    "model": "",
    "model_id": "",
    "model_group": "",
    "end_user": "",
    "key_alias": "",
    "session_id": "",
    "status": "",
    "cache_hit": "",
    "error_message": "",
    "has_min_spend": 0,
    "min_spend": 0.0,
    "has_max_spend": 0,
    "max_spend": 0.0,
    "excluded_api_keys": (),
    "span_call_types": (),
    "span_excluded": 0,
    "has_search": 0,
    "search": "",
    "search_all_time": 0,
    "used_client_oauth_token": "",
    "sort_by": "startTime",
}
_MCP: Final = ("call_mcp_tool", "list_mcp_tools")
_AGENT: Final = ("asend_message",)
_BATCH: Final = ("acreate_batch", "create_batch", "aretrieve_batch", "retrieve_batch")
_ADMIN: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin")
_VIEW_ONLY_ADMIN: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, user_id="viewer")
_INTERNAL_USER: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="user-1")
_ADMIN_KEY_WITHOUT_SPEND_ROUTES: Final = UserAPIKeyAuth(
    user_role=LitellmUserRoles.PROXY_ADMIN,
    user_id="admin",
    api_key="sk-restricted",
    allowed_routes=["/chat/completions"],
)


def _clickhouse_row(request_id: str = "req-1", **overrides: object) -> Mapping[str, object]:
    return {
        "request_id": request_id,
        "litellm_call_id": "call-1",
        "call_type": "acompletion",
        "api_key": "key-hash",
        "spend": 0.25,
        "total_tokens": 22,
        "prompt_tokens": 17,
        "completion_tokens": 5,
        "start_ms": str(_START_MS),
        "end_ms": str(_START_MS + 1_500),
        "completion_start_ms": str(_START_MS + 400),
        "model": "gpt-test",
        "model_id": "deployment-1",
        "model_group": "group-1",
        "custom_llm_provider": "openai",
        "api_base": "https://provider.test",
        "user": "user-1",
        "metadata": '{"requester_ip_address": "10.0.0.7", "user_api_key_alias": "alias-1"}',
        "cache_hit": True,
        "request_tags": ["tag-1"],
        "team_id": "team-1",
        "organization_id": "org-1",
        "end_user": "customer-1",
        "session_id": "session-1",
        "status": "success",
        "error_str": "",
        **overrides,
    }


@dataclass
class FakeClickHouse:
    rows: Sequence[Mapping[str, object]] = ()
    total: object = 0
    payloads: Sequence[Mapping[str, object]] = ()
    error: Exception | None = None
    pages: list[tuple[Mapping[str, object], bool]] = field(default_factory=list)
    counts: list[Mapping[str, object]] = field(default_factory=list)
    lookups: list[Mapping[str, object]] = field(default_factory=list)
    session_rows: Sequence[Mapping[str, object]] = ()
    session_total: object = 0
    session_pages: list[tuple[Mapping[str, object], bool]] = field(default_factory=list)
    session_counts: list[Mapping[str, object]] = field(default_factory=list)
    picked: list[Mapping[str, object]] = field(default_factory=list)
    drawer_pages: list[Mapping[str, object]] = field(default_factory=list)
    drawer_counts: list[Mapping[str, object]] = field(default_factory=list)

    async def list_spend_log_sessions(
        self, params: Mapping[str, object], *, descending: bool
    ) -> Sequence[Mapping[str, object]]:
        """The sessions ``session_rows`` hold, as the statement that picks a page of sessions names them."""
        self.session_pages.append((params, descending))
        if self.error is not None:
            raise self.error
        return [
            {
                "session_key": row["session_id"] or row["request_id"],
                "session_api_key": row["api_key"],
                "last_activity_ms": row["last_activity_ms"],
                "blank": int(not row["session_id"]),
            }
            for row in self.session_rows
        ]

    async def list_picked_spend_log_sessions(self, params: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
        self.picked.append(params)
        if self.error is not None:
            raise self.error
        return self.session_rows

    async def count_spend_log_sessions(self, params: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
        self.session_counts.append(params)
        if self.error is not None:
            raise self.error
        return [{"total": self.session_total}]

    async def list_spend_logs(
        self, params: Mapping[str, object], *, descending: bool
    ) -> Sequence[Mapping[str, object]]:
        self.pages.append((params, descending))
        if self.error is not None:
            raise self.error
        return self.rows

    async def count_spend_logs(self, params: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
        self.counts.append(params)
        if self.error is not None:
            raise self.error
        return [{"total": self.total}]

    async def list_session_spend_logs(self, params: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
        self.drawer_pages.append(params)
        if self.error is not None:
            raise self.error
        return self.rows

    async def count_session_spend_logs(self, params: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
        self.drawer_counts.append(params)
        if self.error is not None:
            raise self.error
        return [{"total": self.total}]

    async def spend_log_payload(self, params: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
        self.lookups.append(params)
        if self.error is not None:
            raise self.error
        return self.payloads

    @property
    def calls(self) -> int:
        return sum(
            map(
                len,
                (
                    self.pages,
                    self.counts,
                    self.lookups,
                    self.session_pages,
                    self.session_counts,
                    self.drawer_pages,
                    self.drawer_counts,
                ),
            )
        )


class FakePostgres:
    """A Postgres holding one spend log, recording every statement it is asked to run."""

    def __init__(self) -> None:
        self.statements: Final[list[str]] = []
        self.db: Final = self
        self.read_db: Final = ReadTargetOf(self)
        self.litellm_spendlogs: Final = self

    async def count(self, where: Mapping[str, object]) -> int:
        self.statements.append(f"count {dict(where)}")
        return 1

    async def query_raw(self, sql: str, *params: object) -> Sequence[Mapping[str, object]]:
        self.statements.append(sql)
        if "COUNT(*)" in sql:
            return [{"total_count": 1}]
        return [
            {
                "request_id": "postgres-row",
                "litellm_call_id": "postgres-call",
                "api_key": "key-hash",
                "user": "user-1",
                "team_id": None,
                "session_id": None,
                "metadata": "{}",
                "messages": [{"role": "user", "content": "from postgres"}],
                "response": {"id": "postgres-row"},
                "proxy_server_request": None,
            }
        ]


@pytest.fixture
def clickhouse(monkeypatch: pytest.MonkeyPatch) -> FakeClickHouse:
    fake: Final = FakeClickHouse()
    monkeypatch.setattr(clickhouse_spend_logs, "process_storage", lambda: fake)
    return fake


@pytest.fixture
def postgres(monkeypatch: pytest.MonkeyPatch) -> FakePostgres:
    fake: Final = FakePostgres()
    monkeypatch.setattr(ps, "prisma_client", fake)
    monkeypatch.setattr(ps, "master_key", None)
    monkeypatch.setattr(ps, "user_custom_auth", None)
    monkeypatch.setattr(
        litellm.logging_callback_manager, "get_active_additional_logging_utils_from_custom_logger", lambda: []
    )
    return fake


@pytest.fixture
def reads_from_clickhouse(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ps, "general_settings", {"read_spend_logs_from_clickhouse": True})


@pytest.fixture
def client() -> Iterator[TestClient]:
    app.dependency_overrides[get_log_team_lookup] = lambda: AsyncMock(return_value=())
    yield TestClient(app)
    app.dependency_overrides.pop(ps.user_api_key_auth, None)
    app.dependency_overrides.pop(get_log_team_lookup, None)


def _get(client: TestClient, path: str, caller: UserAPIKeyAuth = _ADMIN, **params: object):
    app.dependency_overrides[ps.user_api_key_auth] = lambda: caller
    return client.get(path, params=params, headers={"Authorization": "Bearer sk-test"})


@pytest.mark.usefixtures("reads_from_clickhouse")
def test_admin_logs_page_shows_clickhouse_rows_under_the_postgres_names(
    client: TestClient, clickhouse: FakeClickHouse, postgres: FakePostgres
) -> None:
    clickhouse.rows = [_clickhouse_row()]
    clickhouse.total = "1"
    response: Final = _get(client, "/spend/logs/ui", **_WINDOW)
    assert response.status_code == 200, response.text
    assert response.json() == {
        "data": [
            {
                "request_id": "req-1",
                "litellm_call_id": "call-1",
                "call_type": "acompletion",
                "api_key": "key-hash",
                "spend": 0.25,
                "total_tokens": 22,
                "prompt_tokens": 17,
                "completion_tokens": 5,
                "startTime": "2023-11-14T22:13:20.123000+00:00",
                "endTime": "2023-11-14T22:13:21.623000+00:00",
                "completionStartTime": "2023-11-14T22:13:20.523000+00:00",
                "model": "gpt-test",
                "model_id": "deployment-1",
                "model_group": "group-1",
                "custom_llm_provider": "openai",
                "api_base": "https://provider.test",
                "user": "user-1",
                "metadata": {
                    "status": "success",
                    "user_api_key": "key-hash",
                    "requester_ip_address": "10.0.0.7",
                    "user_api_key_alias": "alias-1",
                },
                "cache_hit": "True",
                "cache_key": "",
                "request_tags": ["tag-1"],
                "team_id": "team-1",
                "organization_id": "org-1",
                "end_user": "customer-1",
                "requester_ip_address": "10.0.0.7",
                "session_id": "session-1",
                "status": "success",
                "mcp_namespaced_tool_name": None,
                "agent_id": None,
                "request_duration_ms": 1_500,
                "session_total_count": 1,
            }
        ],
        "total": 1,
        "page": 1,
        "page_size": 50,
        "total_pages": 1,
        "total_is_capped": False,
    }
    assert postgres.statements == []


@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        pytest.param(
            {"status": "failure", "error_str": "rate limited", "metadata": "{}"},
            {"status": "failure", "user_api_key": "key-hash", "error_information": {"error_message": "rate limited"}},
            id="failure-fills-status-and-error",
        ),
        pytest.param(
            {
                "status": "failure",
                "error_str": "rate limited",
                "metadata": (
                    '{"status": "success", "user_api_key": "spoofed",'
                    ' "error_information": {"error_code": "429", "error_message": "spoofed"}}'
                ),
            },
            {
                "status": "failure",
                "user_api_key": "key-hash",
                "error_information": {"error_code": "429", "error_message": "rate limited"},
            },
            id="row-values-win-over-request-metadata-and-extra-error-keys-stay",
        ),
        pytest.param(
            {"status": "failure", "error_str": "rate limited", "metadata": '{"error_information": "text"}'},
            {"status": "failure", "user_api_key": "key-hash", "error_information": {"error_message": "rate limited"}},
            id="stored-error-that-is-not-an-object-is-replaced",
        ),
        pytest.param(
            {"metadata": '{"status": "failure", "error_information": {"error_code": "429"}}'},
            {"status": "success", "user_api_key": "key-hash", "error_information": {"error_code": "429"}},
            id="success-keeps-the-stored-error",
        ),
        pytest.param({"metadata": "not json"}, {"status": "success", "user_api_key": "key-hash"}, id="unparsable"),
        pytest.param({"metadata": "[1, 2]"}, {"status": "success", "user_api_key": "key-hash"}, id="not-an-object"),
        pytest.param({"metadata": ""}, {"status": "success", "user_api_key": "key-hash"}, id="empty"),
    ],
)
def test_row_metadata_carries_status_and_error_the_dashboard_reads(
    stored: Mapping[str, object], expected: Mapping[str, object]
) -> None:
    assert ui_row(_clickhouse_row(**stored))["metadata"] == expected


def test_row_without_metadata_address_or_first_token_time_leaves_them_empty() -> None:
    row: Final = ui_row(_clickhouse_row(metadata="{}", completion_start_ms=None, cache_hit=False, spend=None))
    assert (row["requester_ip_address"], row["completionStartTime"], row["cache_hit"], row["spend"]) == (
        None,
        None,
        "False",
        0.0,
    )


@pytest.mark.parametrize(("stored", "expected"), [(0, 0.0), (2, 2.0), (0.25, 0.25), (None, 0.0)])
def test_row_spend_is_always_a_float(stored: object, expected: float) -> None:
    spend: Final = ui_row(_clickhouse_row(spend=stored))["spend"]
    assert (type(spend), spend) == (float, expected)


def test_row_accepts_unquoted_clickhouse_integers() -> None:
    row: Final = ui_row(_clickhouse_row(start_ms=_START_MS, end_ms=_START_MS + 2))
    assert (row["startTime"], row["request_duration_ms"]) == ("2023-11-14T22:13:20.123000+00:00", 2)


@pytest.mark.parametrize("stored", ["--1", "\u00b2", "1.5", "-", ""])
def test_row_with_a_time_that_is_not_an_integer_leaves_the_time_empty(stored: str) -> None:
    row: Final = ui_row(_clickhouse_row(start_ms=stored))
    assert (row["startTime"], row["request_duration_ms"]) == (None, None)


@pytest.mark.usefixtures("reads_from_clickhouse", "postgres")
def test_every_supported_filter_reaches_clickhouse_as_a_parameter(
    client: TestClient, clickhouse: FakeClickHouse
) -> None:
    response: Final = _get(
        client,
        "/spend/logs/v2",
        **_WINDOW,
        api_key="key-hash",
        team_id="team-1",
        user_id="user-1",
        request_id="req-1",
        model="gpt-test",
        model_id="deployment-1",
        model_group="group-1",
        end_user="customer-1",
        key_alias="alias-1",
        session_id="session",
        status_filter="failure",
        cache_hit_filter="miss",
        min_spend=0,
        max_spend=1.5,
        error_message="rate",
        exclude_internal_health_checks=True,
        span_type="mcp",
        search="needle",
        used_client_oauth_token=True,
        sort_by="spend",
        sort_order="asc",
        page=3,
        page_size=20,
    )
    assert response.status_code == 200, response.text
    spend_filter: Final = {
        **_WINDOW_MS,
        **{f"has_{name}": 1 for name in _FLAGGED_FILTERS},
        "api_key": "key-hash",
        "team_id": "team-1",
        "user_id": "user-1",
        "request_id": "req-1",
        "model": "gpt-test",
        "model_id": "deployment-1",
        "model_group": "group-1",
        "end_user": "customer-1",
        "key_alias": "alias-1",
        "session_id": "session",
        "status": "failure",
        "cache_hit": "miss",
        "error_message": "rate",
        "has_min_spend": 1,
        "min_spend": 0.0,
        "has_max_spend": 1,
        "max_spend": 1.5,
        "excluded_api_keys": _INTERNAL_HEALTH_CHECK_API_KEYS,
        "span_call_types": _MCP,
        "span_excluded": 0,
        "has_search": 1,
        "search": "needle",
        "search_all_time": 0,
        "used_client_oauth_token": "true",
        "sort_by": "spend",
    }
    assert clickhouse.pages == [({**spend_filter, "limit": 20, "offset": 40}, False)]
    assert clickhouse.counts == [{**spend_filter, "limit": SPEND_LOGS_PAGINATION_COUNT_CAP + 1}]


@pytest.mark.usefixtures("reads_from_clickhouse", "postgres")
def test_unset_filters_reach_clickhouse_as_empty_values_newest_first(
    client: TestClient, clickhouse: FakeClickHouse
) -> None:
    assert _get(client, "/spend/logs/ui", **_WINDOW).status_code == 200
    assert clickhouse.pages == [({**_WINDOW_MS, **_UNSET_FILTER, "limit": 50, "offset": 0}, True)]


@pytest.mark.parametrize(
    ("span_type", "call_types", "excluded"),
    [("mcp", _MCP, 0), ("agent", _AGENT, 0), ("batch", _BATCH, 0), ("llm", (*_MCP, *_AGENT, *_BATCH), 1)],
)
@pytest.mark.usefixtures("reads_from_clickhouse", "postgres")
def test_span_type_reaches_clickhouse_as_the_call_types_postgres_filters_on(
    client: TestClient, clickhouse: FakeClickHouse, span_type: str, call_types: tuple[str, ...], excluded: int
) -> None:
    assert _get(client, "/spend/logs/ui", **_WINDOW, span_type=span_type).status_code == 200
    ((page, _),), (count,) = clickhouse.pages, clickhouse.counts
    assert (page["span_call_types"], page["span_excluded"]) == (call_types, excluded)
    assert (count["span_call_types"], count["span_excluded"]) == (call_types, excluded)
    assert all(
        f"'{call_type}'" in spend_management_endpoints._SPAN_TYPE_SQL_CONDITIONS[span_type] for call_type in call_types
    )


@pytest.mark.usefixtures("reads_from_clickhouse", "postgres")
def test_request_id_lookup_without_a_window_searches_all_time(client: TestClient, clickhouse: FakeClickHouse) -> None:
    assert _get(client, "/spend/logs/ui", request_id="req-old").status_code == 200
    (params, _), *_ = clickhouse.pages
    assert (params["request_id"], params["start_ms"]) == ("req-old", 0)
    assert params["end_ms"] > _WRITTEN_AT_MS


@pytest.mark.parametrize("name", _FLAGGED_FILTERS)
@pytest.mark.usefixtures("reads_from_clickhouse", "postgres")
def test_blank_filter_asks_for_rows_with_an_empty_column_instead_of_every_row(
    client: TestClient, clickhouse: FakeClickHouse, name: str
) -> None:
    assert _get(client, "/spend/logs/ui", **_WINDOW, **{name: ""}).status_code == 200
    expected: Final = {**_WINDOW_MS, **_UNSET_FILTER, f"has_{name}": 1}
    assert clickhouse.pages == [({**expected, "limit": 50, "offset": 0}, True)]
    assert clickhouse.counts == [{**expected, "limit": SPEND_LOGS_PAGINATION_COUNT_CAP + 1}]


@pytest.mark.parametrize("name", ["request_id", "status_filter"])
@pytest.mark.parametrize("path", ["/spend/logs/ui", "/spend/logs/v2"])
@pytest.mark.usefixtures("reads_from_clickhouse")
def test_blank_filter_no_stored_request_can_match_is_an_empty_page_without_a_read(
    client: TestClient, clickhouse: FakeClickHouse, postgres: FakePostgres, path: str, name: str
) -> None:
    response: Final = _get(client, path, **_WINDOW, **{name: ""})
    assert response.status_code == 200, response.text
    assert response.json() == {
        "data": [],
        "total": 0,
        "page": 1,
        "page_size": 50,
        "total_pages": 0,
        "total_is_capped": False,
    }
    assert (clickhouse.calls, postgres.statements) == (0, [])


@pytest.mark.usefixtures("reads_from_clickhouse", "postgres")
def test_blank_session_filter_matches_every_row(client: TestClient, clickhouse: FakeClickHouse) -> None:
    assert _get(client, "/spend/logs/ui", **_WINDOW, session_id="").status_code == 200
    assert clickhouse.pages == [({**_WINDOW_MS, **_UNSET_FILTER, "limit": 50, "offset": 0}, True)]


@pytest.mark.usefixtures("reads_from_clickhouse", "postgres")
def test_window_beyond_what_clickhouse_stores_is_moved_to_its_bounds(
    client: TestClient, clickhouse: FakeClickHouse
) -> None:
    response: Final = _get(client, "/spend/logs/ui", start_date="0001-01-01 00:00:00", end_date="9999-12-31 23:59:59")
    assert response.status_code == 200, response.text
    (page, _), count = clickhouse.pages[-1], clickhouse.counts[-1]
    bounds: Final = (-2_208_988_800_000, 10_413_791_999_999)
    assert (page["start_ms"], page["end_ms"]) == bounds
    assert (count["start_ms"], count["end_ms"]) == bounds
    assert (
        datetime.fromtimestamp(bounds[0] / 1000, timezone.utc),
        datetime.fromtimestamp((bounds[1] + 1) / 1000, timezone.utc),
    ) == (datetime(1900, 1, 1, tzinfo=timezone.utc), datetime(2300, 1, 1, tzinfo=timezone.utc))


@pytest.mark.parametrize("path", ["/spend/logs/ui", "/spend/logs/v2"])
@pytest.mark.usefixtures("reads_from_clickhouse")
def test_page_past_what_clickhouse_can_offset_is_refused(
    client: TestClient, clickhouse: FakeClickHouse, postgres: FakePostgres, path: str
) -> None:
    response: Final = _get(client, path, **_WINDOW, page=2**63, page_size=1)
    assert response.status_code == 400, response.text
    error: Final = response.json()["error"]
    assert (error["message"], error["type"], error["param"]) == ("page is out of range", "bad_request", "page")
    assert (clickhouse.calls, postgres.statements) == (0, [])


@pytest.mark.usefixtures("reads_from_clickhouse", "postgres")
def test_largest_page_clickhouse_can_offset_is_read(client: TestClient, clickhouse: FakeClickHouse) -> None:
    assert _get(client, "/spend/logs/ui", **_WINDOW, page=2**63 - 1, page_size=1).status_code == 200
    ((page, _),) = clickhouse.pages
    assert (page["limit"], page["offset"]) == (1, 2**63 - 2)


@pytest.mark.parametrize(
    "params", [{"error_code": "429"}, {"min_spend": "nan"}, {"page": 2**63}], ids=["unsupported", "non-finite", "page"]
)
@pytest.mark.usefixtures("reads_from_clickhouse", "postgres", "clickhouse")
def test_refused_request_is_not_logged_as_a_server_error(
    client: TestClient, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch, params: Mapping[str, object]
) -> None:
    monkeypatch.setattr(logging.getLogger("LiteLLM Proxy"), "propagate", True)
    with caplog.at_level(logging.DEBUG, logger="LiteLLM Proxy"):
        assert _get(client, "/spend/logs/ui", **_WINDOW, **params).status_code == 400
    assert [record.getMessage() for record in caplog.records if record.levelno >= logging.ERROR] == []


@pytest.mark.usefixtures("reads_from_clickhouse", "postgres")
def test_clickhouse_failure_is_logged_as_a_server_error(
    client: TestClient, clickhouse: FakeClickHouse, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging.getLogger("LiteLLM Proxy"), "propagate", True)
    clickhouse.error = RuntimeError("ClickHouse query failed with HTTP status 500")
    with caplog.at_level(logging.DEBUG, logger="LiteLLM Proxy"):
        assert _get(client, "/spend/logs/ui", **_WINDOW).status_code == 503
    assert any(record.levelno >= logging.ERROR for record in caplog.records)


@pytest.mark.parametrize(
    ("path", "all_time"), [("/spend/logs/ui", 1), ("/spend/logs/v2", 0)], ids=["logs-page", "public-route"]
)
@pytest.mark.usefixtures("reads_from_clickhouse", "postgres")
def test_search_finds_a_request_id_at_any_time_only_from_the_logs_page(
    client: TestClient, clickhouse: FakeClickHouse, path: str, all_time: int
) -> None:
    assert _get(client, path, **_WINDOW, search="needle").status_code == 200
    expected: Final = {**_WINDOW_MS, **_UNSET_FILTER, "has_search": 1, "search": "needle", "search_all_time": all_time}
    assert clickhouse.pages == [({**expected, "limit": 50, "offset": 0}, True)]
    assert clickhouse.counts == [{**expected, "limit": SPEND_LOGS_PAGINATION_COUNT_CAP + 1}]


@pytest.mark.parametrize(("sent", "stored"), [("true", "true"), ("false", "false")])
@pytest.mark.usefixtures("reads_from_clickhouse", "postgres")
def test_credential_filter_reaches_clickhouse_as_the_stored_json_value(
    client: TestClient, clickhouse: FakeClickHouse, sent: str, stored: str
) -> None:
    assert _get(client, "/spend/logs/ui", **_WINDOW, used_client_oauth_token=sent).status_code == 200
    ((page, _),), (count,) = clickhouse.pages, clickhouse.counts
    assert (page["used_client_oauth_token"], count["used_client_oauth_token"]) == (stored, stored)


@pytest.mark.parametrize(
    "sort_by", ["spend", "total_tokens", "startTime", "endTime", "request_duration_ms", "model", "ttft_ms"]
)
@pytest.mark.parametrize(("sort_order", "descending"), [("desc", True), ("asc", False)])
@pytest.mark.usefixtures("reads_from_clickhouse", "postgres")
def test_every_sort_the_logs_page_offers_reaches_clickhouse(
    client: TestClient, clickhouse: FakeClickHouse, sort_by: str, sort_order: str, descending: bool
) -> None:
    assert _get(client, "/spend/logs/ui", **_WINDOW, sort_by=sort_by, sort_order=sort_order).status_code == 200
    assert clickhouse.pages == [
        ({**_WINDOW_MS, **_UNSET_FILTER, "sort_by": sort_by, "limit": 50, "offset": 0}, descending)
    ]


@pytest.mark.parametrize("caller", [_ADMIN, _VIEW_ONLY_ADMIN], ids=["admin", "view-only-admin"])
@pytest.mark.usefixtures("reads_from_clickhouse")
def test_session_drawer_reads_the_session_from_clickhouse(
    client: TestClient, clickhouse: FakeClickHouse, postgres: FakePostgres, caller: UserAPIKeyAuth
) -> None:
    clickhouse.rows = [_clickhouse_row("req-2"), _clickhouse_row("req-1")]
    clickhouse.total = "7"
    response: Final = _get(client, "/spend/logs/session/ui", caller, session_id="session-1", page=2, page_size=2)
    assert response.status_code == 200, response.text
    body: Final = response.json()
    assert {name: value for name, value in body.items() if name != "data"} == {
        "total": 7,
        "page": 2,
        "page_size": 2,
        "total_pages": 4,
        "total_is_capped": False,
    }
    assert body["data"] == [dict(ui_row(_clickhouse_row("req-2"))), dict(ui_row(_clickhouse_row("req-1")))]
    (page,), (count,) = clickhouse.drawer_pages, clickhouse.drawer_counts
    session: Final = {"session_id": "session-1", "start_ms": 0}
    assert {name: value for name, value in page.items() if name != "end_ms"} == {**session, "limit": 2, "offset": 2}
    assert {name: value for name, value in count.items() if name != "end_ms"} == {
        **session,
        "limit": SPEND_LOGS_PAGINATION_COUNT_CAP + 1,
    }
    assert page["end_ms"] == count["end_ms"] > _WRITTEN_AT_MS
    assert (clickhouse.pages, clickhouse.counts, postgres.statements) == ([], [], [])


@pytest.mark.usefixtures("reads_from_clickhouse")
def test_session_drawer_with_a_blank_session_is_empty_without_a_read(
    client: TestClient, clickhouse: FakeClickHouse, postgres: FakePostgres
) -> None:
    response: Final = _get(client, "/spend/logs/session/ui", session_id="")
    assert (response.status_code, response.json()) == (
        200,
        {"data": [], "total": 0, "page": 1, "page_size": 50, "total_pages": 0, "total_is_capped": False},
    )
    assert (clickhouse.calls, postgres.statements) == (0, [])


@pytest.mark.usefixtures("reads_from_clickhouse")
def test_session_drawer_says_when_the_session_has_more_requests_than_the_total_it_counts_to(
    client: TestClient, clickhouse: FakeClickHouse
) -> None:
    clickhouse.rows = [_clickhouse_row("req-1")]
    clickhouse.total = str(SPEND_LOGS_PAGINATION_COUNT_CAP + 1)
    body: Final = _get(client, "/spend/logs/session/ui", session_id="session-1").json()
    assert (body["total"], body["total_pages"], body["total_is_capped"]) == (
        SPEND_LOGS_PAGINATION_COUNT_CAP,
        SPEND_LOGS_PAGINATION_COUNT_CAP // 50,
        True,
    )


@pytest.mark.usefixtures("reads_from_clickhouse")
def test_session_drawer_clickhouse_failure_is_a_503_without_a_postgres_read(
    client: TestClient, clickhouse: FakeClickHouse, postgres: FakePostgres
) -> None:
    clickhouse.error = RuntimeError("ClickHouse query failed with HTTP status 500")
    response: Final = _get(client, "/spend/logs/session/ui", session_id="session-1")
    assert response.status_code == 503, response.text
    assert "ClickHouse" in response.json()["error"]["message"]
    assert postgres.statements == []


@pytest.mark.usefixtures("reads_from_clickhouse")
def test_session_drawer_page_past_what_clickhouse_can_offset_is_refused(
    client: TestClient, clickhouse: FakeClickHouse, postgres: FakePostgres
) -> None:
    response: Final = _get(client, "/spend/logs/session/ui", session_id="session-1", page=2**63, page_size=1)
    assert response.status_code == 400, response.text
    assert response.json()["error"]["param"] == "page"
    assert (clickhouse.calls, postgres.statements) == (0, [])


@pytest.mark.parametrize(
    ("setting", "caller"),
    [
        pytest.param(False, _ADMIN, id="setting-off"),
        pytest.param(True, _INTERNAL_USER, id="internal-user"),
        pytest.param(True, _ADMIN_KEY_WITHOUT_SPEND_ROUTES, id="admin-reading-as-key"),
    ],
)
def test_session_drawer_outside_the_gate_reads_postgres(
    client: TestClient,
    clickhouse: FakeClickHouse,
    postgres: FakePostgres,
    monkeypatch: pytest.MonkeyPatch,
    setting: bool,
    caller: UserAPIKeyAuth,
) -> None:
    monkeypatch.setattr(ps, "general_settings", {"read_spend_logs_from_clickhouse": setting})
    clickhouse.rows = [_clickhouse_row("clickhouse-row")]
    response: Final = _get(client, "/spend/logs/session/ui", caller, session_id="session-1")
    assert response.status_code == 200, response.text
    assert [row["request_id"] for row in response.json()["data"]] == ["postgres-row"]
    assert (clickhouse.calls, len(postgres.statements) > 0) == (0, True)


@dataclass
class CountFails(FakeClickHouse):
    """Fails every count, and holds every page and drawer read until it is cancelled, recording the cancellation."""

    cancelled: list[str] = field(default_factory=list)

    async def _held(self, read: str) -> Sequence[Mapping[str, object]]:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled.append(read)
            raise
        return ()

    async def list_spend_logs(
        self, params: Mapping[str, object], *, descending: bool
    ) -> Sequence[Mapping[str, object]]:
        return await self._held("page")

    async def list_session_spend_logs(self, params: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
        return await self._held("drawer")

    async def count_spend_logs(self, params: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
        raise RuntimeError("ClickHouse query failed with HTTP status 500")

    async def count_session_spend_logs(self, params: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
        raise RuntimeError("ClickHouse query failed with HTTP status 500")


@pytest.mark.parametrize("read", ["page", "drawer"])
def test_failed_count_is_a_503_that_stops_the_read_beside_it(read: str) -> None:
    storage: Final = CountFails()

    async def scenario() -> tuple[str, Sequence[str]]:
        with pytest.raises(ProxyException) as raised:
            await (
                clickhouse_spend_logs.list_spend_logs(
                    clickhouse_spend_logs.SpendLogListRequest(page=1, page_size=50, count_cap=10), storage=storage
                )
                if read == "page"
                else clickhouse_spend_logs.session_spend_logs(
                    "session-1", page=1, page_size=50, count_cap=10, storage=storage
                )
            )
        await asyncio.sleep(0)
        return str(raised.value.code), tuple(storage.cancelled)

    assert asyncio.run(scenario()) == ("503", (read,))


def test_missing_window_runs_from_the_epoch_to_a_day_past_now() -> None:
    now: Final = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    assert window_ms(None, None, now) == (0, 1_767_355_200_000)
    assert window_ms(
        datetime(2026, 1, 1, tzinfo=timezone.utc), datetime(2026, 1, 1, 0, 0, 1, tzinfo=timezone.utc), now
    ) == (
        1_767_225_600_000,
        1_767_225_601_000,
    )


@pytest.mark.parametrize(
    ("name", "value"),
    [("error_code", "429"), ("error_code", "")],
)
@pytest.mark.parametrize("path", ["/spend/logs/ui", "/spend/logs/v2"])
@pytest.mark.usefixtures("reads_from_clickhouse")
def test_filter_clickhouse_cannot_honor_is_refused(
    client: TestClient, clickhouse: FakeClickHouse, postgres: FakePostgres, path: str, name: str, value: str
) -> None:
    response: Final = _get(client, path, **_WINDOW, **{name: value})
    assert response.status_code == 400, response.text
    error: Final = response.json()["error"]
    assert error["message"] == f"{name} is not supported when spend logs are read from ClickHouse"
    assert (error["type"], error["param"]) == ("bad_request", name)
    assert (clickhouse.calls, postgres.statements) == (0, [])


@pytest.mark.parametrize("name", ["min_spend", "max_spend"])
@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
@pytest.mark.usefixtures("reads_from_clickhouse")
def test_spend_bound_that_is_not_a_finite_number_is_refused(
    client: TestClient, clickhouse: FakeClickHouse, postgres: FakePostgres, name: str, value: str
) -> None:
    response: Final = _get(client, "/spend/logs/ui", **_WINDOW, **{name: value})
    assert response.status_code == 400, response.text
    error: Final = response.json()["error"]
    assert (error["message"], error["type"], error["param"]) == (f"{name} must be a finite number", "bad_request", name)
    assert (clickhouse.calls, postgres.statements) == (0, [])


@pytest.mark.parametrize("path", ["/spend/logs/ui", "/spend/logs/v2"])
@pytest.mark.parametrize(
    ("setting", "caller", "reads_clickhouse"),
    [
        pytest.param(True, _ADMIN, True, id="admin"),
        pytest.param(True, _VIEW_ONLY_ADMIN, True, id="view-only-admin"),
        pytest.param(False, _ADMIN, False, id="setting-off"),
        pytest.param(None, _ADMIN, False, id="setting-unset"),
        pytest.param("true", _ADMIN, False, id="setting-not-a-boolean"),
        pytest.param(True, _INTERNAL_USER, False, id="internal-user"),
        pytest.param(True, _ADMIN_KEY_WITHOUT_SPEND_ROUTES, False, id="admin-reading-as-key"),
    ],
)
def test_only_an_admin_with_the_setting_on_reads_clickhouse(
    client: TestClient,
    clickhouse: FakeClickHouse,
    postgres: FakePostgres,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    setting: object,
    caller: UserAPIKeyAuth,
    reads_clickhouse: bool,
) -> None:
    monkeypatch.setattr(ps, "general_settings", {"read_spend_logs_from_clickhouse": setting})
    clickhouse.rows = [_clickhouse_row("clickhouse-row")]
    clickhouse.total = 1
    response: Final = _get(client, path, caller, **_WINDOW)
    assert response.status_code == 200, response.text
    assert [row["request_id"] for row in response.json()["data"]] == [
        "clickhouse-row" if reads_clickhouse else "postgres-row"
    ]
    assert (clickhouse.calls > 0, len(postgres.statements) > 0) == (reads_clickhouse, not reads_clickhouse)


_SESSION_FILTER: Final[Mapping[str, object]] = {
    **_UNSET_FILTER,
    "session_status": "",
    "agent_call_types": _AGENT,
    "mcp_call_types": _MCP,
}
_NO_CURSOR: Final[Mapping[str, object]] = {"has_cursor": 0, "cursor_ms": 0, "cursor_session": "", "cursor_api_key": ""}
_CHAT_TOTALS: Final[Mapping[str, object]] = {
    "session_total_count": "4",
    "session_total_spend": 7.5,
    "session_total_duration_ms": "1000",
    "mcp_tool_call_count": "1",
    "mcp_tool_call_spend": 0.5,
    "session_cache_hit_count": "1",
    "session_llm_count": "3",
    "session_agent_count": "0",
    "session_total_prompt_tokens": "31",
    "session_total_completion_tokens": "16",
    "session_total_tokens": "47",
    "session_models": ["claude", "gpt"],
}


def _session_row(
    request_id: str, session_id: str, last_activity_ms: int = _START_MS, **totals: object
) -> Mapping[str, object]:
    """A row of a page of sessions: ClickHouse totals every session, a request without one included."""
    return _clickhouse_row(
        request_id,
        **{**_CHAT_TOTALS, "session_id": session_id, "last_activity_ms": str(last_activity_ms), **totals},
    )


@pytest.mark.usefixtures("reads_from_clickhouse", "postgres")
def test_grouped_logs_page_shows_one_row_per_session_with_the_session_totals(
    client: TestClient, clickhouse: FakeClickHouse
) -> None:
    clickhouse.session_rows = [_session_row("req-chat", "chat"), _session_row("req-lone", "")]
    clickhouse.session_total = 2
    response: Final = _get(client, "/spend/logs/ui", **_WINDOW, group_by_session=True)
    assert response.status_code == 200, response.text
    chat, lone = response.json()["data"]
    assert {key: value for key, value in chat.items() if key not in ui_row(_clickhouse_row())} | {
        "session_total_count": chat["session_total_count"]
    } == {
        "session_total_count": 4,
        "session_total_spend": 7.5,
        "session_total_duration_ms": 1000,
        "mcp_tool_call_count": 1,
        "mcp_tool_call_spend": 0.5,
        "session_cache_hit_count": 1,
        "session_llm_count": 3,
        "session_agent_count": 0,
        "session_total_prompt_tokens": 31,
        "session_total_completion_tokens": 16,
        "session_total_tokens": 47,
        "session_models": ["claude", "gpt"],
        "session_models_truncated": False,
    }
    assert (chat["request_id"], chat["session_id"]) == ("req-chat", "chat")
    assert lone == {**ui_row(_clickhouse_row("req-lone", session_id="")), "session_total_count": 1}
    assert clickhouse.pages == clickhouse.counts == []


def test_session_row_carries_every_total_postgres_adds_to_a_session() -> None:
    row: Final = clickhouse_spend_logs.session_row(_session_row("req-chat", "chat"))
    request: Final = ui_row(_clickhouse_row("req-chat", session_id="chat"))
    assert row == {
        **request,
        "session_total_count": 4,
        "session_total_spend": 7.5,
        "session_total_duration_ms": 1000,
        "mcp_tool_call_count": 1,
        "mcp_tool_call_spend": 0.5,
        "session_cache_hit_count": 1,
        "session_llm_count": 3,
        "session_agent_count": 0,
        "session_total_prompt_tokens": 31,
        "session_total_completion_tokens": 16,
        "session_total_tokens": 47,
        "session_models": ["claude", "gpt"],
        "session_models_truncated": False,
    }


def test_session_without_mcp_calls_carries_no_mcp_totals() -> None:
    row: Final = clickhouse_spend_logs.session_row(
        _session_row("req-chat", "chat", mcp_tool_call_count="0", mcp_tool_call_spend=0)
    )
    assert ("mcp_tool_call_count" in row, "mcp_tool_call_spend" in row, row["session_llm_count"]) == (False, False, 3)


@pytest.mark.parametrize(("stored", "truncated"), [(10, False), (11, True)])
def test_session_models_stop_at_ten_and_say_so(stored: int, truncated: bool) -> None:
    models: Final = [f"model-{index:02}" for index in range(stored)]
    row: Final = clickhouse_spend_logs.session_row(_session_row("req-chat", "chat", session_models=models))
    assert (row["session_models"], row["session_models_truncated"]) == (models[:10], truncated)


@pytest.mark.usefixtures("reads_from_clickhouse", "postgres")
def test_grouped_logs_page_picks_sessions_one_past_the_page_and_reads_the_shown_ones_by_name(
    client: TestClient, clickhouse: FakeClickHouse
) -> None:
    clickhouse.session_rows = [
        _session_row("req-chat", "chat"),
        _session_row("req-lone", ""),
        _session_row("req-other", "other", 5, api_key="key-2", session_total_count="2"),
        _session_row("req-next-page", "next"),
    ]
    clickhouse.session_total = 9
    response: Final = _get(
        client, "/spend/logs/ui", **_WINDOW, page=2, page_size=3, group_by_session=True, sort_order="asc"
    )
    assert response.status_code == 200, response.text
    assert clickhouse.session_pages == [
        ({**_WINDOW_MS, **_SESSION_FILTER, **_NO_CURSOR, "limit": 4, "offset": 3}, False)
    ]
    assert clickhouse.session_counts == [
        {**_WINDOW_MS, **_SESSION_FILTER, "limit": SPEND_LOGS_PAGINATION_COUNT_CAP + 1}
    ]
    assert clickhouse.calls == 2
    assert [
        (picked["picked_sessions"], picked["picked_api_keys"], picked["picked_requests"], picked["start_ms"])
        for picked in clickhouse.picked
    ] == [(("chat", "req-lone", "other"), ("key-hash", "key-hash", "key-2"), ("req-lone",), _WINDOW_MS["start_ms"])]
    body: Final = response.json()
    assert [row["request_id"] for row in body["data"]] == ["req-chat", "req-lone", "req-other"]
    assert [row["session_total_count"] for row in body["data"]] == [4, 1, 2]
    assert {key: value for key, value in body.items() if key != "data"} == {
        "total": 9,
        "page": 2,
        "page_size": 3,
        "total_pages": 3,
        "total_is_capped": False,
        "has_more": True,
        "next_session_cursor": "5|key-2|other",
    }


@pytest.mark.usefixtures("reads_from_clickhouse", "postgres")
def test_page_with_no_session_past_it_is_the_last(client: TestClient, clickhouse: FakeClickHouse) -> None:
    clickhouse.session_rows = [_session_row("req-1", ""), _session_row("req-2", "")]
    body: Final = _get(client, "/spend/logs/ui", **_WINDOW, page_size=2, group_by_session=True).json()
    assert (len(body["data"]), body["has_more"], body["next_session_cursor"]) == (2, False, None)


@pytest.mark.usefixtures("reads_from_clickhouse", "postgres")
def test_ungrouped_total_stops_at_the_count_cap(client: TestClient, clickhouse: FakeClickHouse) -> None:
    clickhouse.rows = [_clickhouse_row()]
    clickhouse.total = SPEND_LOGS_PAGINATION_COUNT_CAP + 1
    body: Final = _get(client, "/spend/logs/ui", **_WINDOW).json()
    assert (body["total"], body["total_is_capped"]) == (SPEND_LOGS_PAGINATION_COUNT_CAP, True)


@pytest.mark.usefixtures("reads_from_clickhouse", "postgres")
def test_cursor_of_a_sessionless_request_names_the_request(client: TestClient, clickhouse: FakeClickHouse) -> None:
    clickhouse.session_rows = [_session_row("req-lone", "", 7), _session_row("req-next", "")]
    body: Final = _get(client, "/spend/logs/ui", **_WINDOW, page_size=1, group_by_session=True).json()
    assert body["next_session_cursor"] == "7|key-hash|req-lone"


@pytest.mark.usefixtures("reads_from_clickhouse", "postgres")
def test_next_session_cursor_starts_the_following_page_after_that_session(
    client: TestClient, clickhouse: FakeClickHouse
) -> None:
    response: Final = _get(
        client, "/spend/logs/ui", **_WINDOW, page=3, group_by_session=True, session_cursor="1700|key|1|chat|a"
    )
    assert response.status_code == 200, response.text
    ((params, _),) = clickhouse.session_pages
    assert {name: params[name] for name in (*_NO_CURSOR, "offset")} == {
        "has_cursor": 1,
        "cursor_ms": 1700,
        "cursor_api_key": "key",
        "cursor_session": "1|chat|a",
        "offset": 0,
    }
    assert "has_cursor" not in clickhouse.session_counts[0]


@pytest.mark.parametrize(
    "session_cursor",
    [
        "2023-11-14 22:13:20.123|key|chat",
        "1700|key|",
        "1700|key",
        "1700",
        "|key|chat",
        str(2**63) + "|key|chat",
        "--1|key|chat",
        "\u00b2|key|chat",
    ],
)
@pytest.mark.usefixtures("reads_from_clickhouse", "postgres")
def test_cursor_clickhouse_did_not_write_pages_by_number(
    client: TestClient, clickhouse: FakeClickHouse, session_cursor: str
) -> None:
    response: Final = _get(
        client, "/spend/logs/ui", **_WINDOW, page=3, group_by_session=True, session_cursor=session_cursor
    )
    assert response.status_code == 200, response.text
    ((params, _),) = clickhouse.session_pages
    assert {name: params[name] for name in (*_NO_CURSOR, "offset")} == {**_NO_CURSOR, "offset": 100}


@pytest.mark.parametrize(
    "params",
    [pytest.param({"sort_by": "spend"}, id="another-sort"), pytest.param({"request_id": "req-1"}, id="one-request")],
)
@pytest.mark.usefixtures("reads_from_clickhouse", "postgres")
def test_sessions_out_of_their_default_order_are_paged_by_number_alone(
    client: TestClient, clickhouse: FakeClickHouse, params: Mapping[str, object]
) -> None:
    clickhouse.session_rows = [_session_row("req-1", "chat"), _session_row("req-2", "next")]
    response: Final = _get(
        client,
        "/spend/logs/ui",
        **_WINDOW,
        **params,
        page=2,
        page_size=1,
        group_by_session=True,
        session_cursor="1700|key|chat",
    )
    assert response.status_code == 200, response.text
    ((sent, _),) = clickhouse.session_pages
    assert (sent["has_cursor"], sent["offset"], sent["limit"]) == (0, 1, 2)
    assert set(response.json()) == {"data", "total", "page", "page_size", "total_pages", "total_is_capped"}
    assert [row["request_id"] for row in response.json()["data"]] == ["req-1"]


@pytest.mark.usefixtures("reads_from_clickhouse", "postgres")
def test_grouped_status_filter_is_asked_of_the_session_not_of_each_request(
    client: TestClient, clickhouse: FakeClickHouse
) -> None:
    assert _get(client, "/spend/logs/ui", **_WINDOW, group_by_session=True, status_filter="failure").status_code == 200
    ((page, _),), (count,) = clickhouse.session_pages, clickhouse.session_counts
    assert (page["status"], page["session_status"]) == ("", "failure")
    assert (count["status"], count["session_status"]) == ("", "failure")


@pytest.mark.usefixtures("reads_from_clickhouse", "postgres")
def test_grouped_blank_status_filter_is_an_empty_page_without_a_read(
    client: TestClient, clickhouse: FakeClickHouse
) -> None:
    body: Final = _get(client, "/spend/logs/ui", **_WINDOW, group_by_session=True, status_filter="").json()
    assert (body["data"], body["total"], body["has_more"], clickhouse.calls) == ([], 0, False, 0)


@pytest.mark.parametrize(
    ("path", "params"),
    [
        pytest.param("/spend/logs/ui", {"search": "needle"}, id="search"),
        pytest.param("/spend/logs/v2", {}, id="v2"),
        pytest.param("/spend/logs/ui", {"group_by_session": False}, id="not-grouped"),
    ],
)
@pytest.mark.usefixtures("reads_from_clickhouse", "postgres")
def test_requests_stay_ungrouped_where_postgres_does_not_group_them(
    client: TestClient, clickhouse: FakeClickHouse, path: str, params: Mapping[str, object]
) -> None:
    clickhouse.rows = [_clickhouse_row("req-1"), _clickhouse_row("req-2")]
    clickhouse.total = 2
    body: Final = _get(client, path, **{"group_by_session": True, **_WINDOW, **params}).json()
    assert [row["request_id"] for row in body["data"]] == ["req-1", "req-2"]
    assert (len(clickhouse.pages), clickhouse.session_pages) == (1, [])
    assert set(body) == {"data", "total", "page", "page_size", "total_pages", "total_is_capped"}


@pytest.mark.usefixtures("reads_from_clickhouse")
def test_failed_session_read_is_a_503_without_a_postgres_read(
    client: TestClient, clickhouse: FakeClickHouse, postgres: FakePostgres
) -> None:
    clickhouse.error = RuntimeError("query failed with HTTP status 500")
    response: Final = _get(client, "/spend/logs/ui", **_WINDOW, group_by_session=True)
    assert response.status_code == 503
    assert postgres.statements == []


@pytest.mark.usefixtures("reads_from_clickhouse", "postgres")
def test_session_count_clickhouse_did_not_answer_is_a_503(client: TestClient, clickhouse: FakeClickHouse) -> None:
    clickhouse.session_total = None
    assert _get(client, "/spend/logs/ui", **_WINDOW, group_by_session=True).status_code == 503


@pytest.mark.parametrize(
    ("path", "params"),
    [
        pytest.param("/spend/logs/ui", {}, id="ui-ungrouped"),
        pytest.param("/spend/logs/v2", {"group_by_session": True}, id="v2-grouped"),
    ],
)
@pytest.mark.usefixtures("reads_from_clickhouse", "postgres")
def test_session_cursor_fields_are_only_on_grouped_logs_page_calls(
    client: TestClient, clickhouse: FakeClickHouse, path: str, params: Mapping[str, object]
) -> None:
    clickhouse.rows = [_clickhouse_row()]
    clickhouse.total = 120
    body: Final = _get(client, path, **_WINDOW, page_size=1, **params).json()
    assert set(body) == {"data", "total", "page", "page_size", "total_pages", "total_is_capped"}


@pytest.mark.usefixtures("reads_from_clickhouse", "postgres")
def test_total_stops_at_the_count_cap(client: TestClient, clickhouse: FakeClickHouse) -> None:
    clickhouse.session_rows = [_session_row(f"req-{index}", "") for index in range(51)]
    clickhouse.session_total = SPEND_LOGS_PAGINATION_COUNT_CAP + 1
    body: Final = _get(client, "/spend/logs/ui", **_WINDOW, group_by_session=True).json()
    assert (body["total"], body["total_is_capped"], body["total_pages"], body["has_more"]) == (
        SPEND_LOGS_PAGINATION_COUNT_CAP,
        True,
        SPEND_LOGS_PAGINATION_COUNT_CAP // 50,
        True,
    )


@pytest.mark.parametrize("path", ["/spend/logs/ui", "/spend/logs/v2"])
@pytest.mark.usefixtures("reads_from_clickhouse")
def test_clickhouse_failure_is_a_503_without_a_postgres_read(
    client: TestClient, clickhouse: FakeClickHouse, postgres: FakePostgres, path: str
) -> None:
    clickhouse.error = RuntimeError("ClickHouse query failed with HTTP status 500")
    response: Final = _get(client, path, **_WINDOW)
    assert response.status_code == 503, response.text
    assert "ClickHouse" in response.json()["error"]["message"]
    assert postgres.statements == []


@pytest.mark.usefixtures("reads_from_clickhouse")
def test_missing_clickhouse_url_is_a_503_without_a_postgres_read(
    client: TestClient, postgres: FakePostgres, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CLICKHOUSE_URL", raising=False)
    clickhouse_spend_logs.process_storage.cache_clear()
    response: Final = _get(client, "/spend/logs/ui", **_WINDOW)
    assert response.status_code == 503, response.text
    assert "CLICKHOUSE_URL" in response.json()["error"]["message"]
    assert postgres.statements == []


@pytest.mark.usefixtures("reads_from_clickhouse")
def test_detail_serves_the_clickhouse_payload_inside_the_window(
    client: TestClient, clickhouse: FakeClickHouse, postgres: FakePostgres
) -> None:
    clickhouse.payloads = [
        {"request_id": "req-1", "messages": '[{"role": "user", "content": "hi"}]', "response": "plain text"}
    ]
    response: Final = _get(client, "/spend/logs/ui/call-1", **_WINDOW)
    assert response.status_code == 200, response.text
    assert response.json() == {
        "messages": [{"role": "user", "content": "hi"}],
        "response": "plain text",
        "proxy_server_request": None,
    }
    assert clickhouse.lookups == [{"request_id": "call-1", **_WINDOW_MS}]
    assert postgres.statements == []


_TOKEN: Final = "_".join(("ghp", "abcdefghijklmnopqrstuvwxyz0123456789"))


@pytest.mark.parametrize("caller", [_ADMIN, _VIEW_ONLY_ADMIN], ids=["admin", "view-only-admin"])
@pytest.mark.parametrize(
    ("redact_tokens", "shown"),
    [
        pytest.param(True, "REDACTED_BY_LITELM", id="masked"),
        pytest.param(False, _TOKEN, id="setting-off"),
        pytest.param(None, _TOKEN, id="setting-unset"),
        pytest.param("true", _TOKEN, id="setting-not-a-boolean"),
    ],
)
def test_detail_masks_tokens_in_the_clickhouse_payload_when_spend_logs_mask_them(
    client: TestClient,
    clickhouse: FakeClickHouse,
    monkeypatch: pytest.MonkeyPatch,
    caller: UserAPIKeyAuth,
    redact_tokens: object,
    shown: str,
) -> None:
    monkeypatch.setattr(
        ps,
        "general_settings",
        {
            "read_spend_logs_from_clickhouse": True,
            **({} if redact_tokens is None else {"redact_tokens_in_spend_logs": redact_tokens}),
        },
    )
    clickhouse.payloads = [
        {
            "request_id": "req-1",
            "messages": json.dumps([{"role": "tool", "content": f"token {_TOKEN} in a tool result"}]),
            "response": f"plain text with {_TOKEN}",
        }
    ]
    assert _get(client, "/spend/logs/ui/req-1", caller, **_WINDOW).json() == {
        "messages": [{"role": "tool", "content": f"token {shown} in a tool result"}],
        "response": f"plain text with {shown}",
        "proxy_server_request": None,
    }


@pytest.mark.parametrize(
    ("messages", "response"),
    [("", ""), ("{}", "{}"), ("[]", None), ("null", '""')],
    ids=["blank", "objects", "list", "null"],
)
@pytest.mark.usefixtures("reads_from_clickhouse")
def test_detail_falls_through_to_postgres_when_clickhouse_stored_no_payload(
    client: TestClient, clickhouse: FakeClickHouse, postgres: FakePostgres, messages: object, response: object
) -> None:
    clickhouse.payloads = [{"request_id": "postgres-row", "messages": messages, "response": response}]
    served: Final = _get(client, "/spend/logs/ui/postgres-row")
    assert served.status_code == 200, served.text
    assert served.json()["messages"] == [{"role": "user", "content": "from postgres"}]
    assert len(clickhouse.lookups) == 1


@pytest.mark.usefixtures("reads_from_clickhouse", "postgres")
def test_detail_with_only_a_response_is_served_from_clickhouse(client: TestClient, clickhouse: FakeClickHouse) -> None:
    clickhouse.payloads = [{"request_id": "req-1", "messages": "{}", "response": '{"id": "resp-1"}'}]
    assert _get(client, "/spend/logs/ui/req-1").json() == {
        "messages": {},
        "response": {"id": "resp-1"},
        "proxy_server_request": None,
    }


@pytest.mark.usefixtures("reads_from_clickhouse", "postgres")
def test_detail_without_a_window_searches_all_time(client: TestClient, clickhouse: FakeClickHouse) -> None:
    clickhouse.payloads = [{"request_id": "req-1", "messages": "", "response": ""}]
    assert _get(client, "/spend/logs/ui/req-1").status_code == 200
    (lookup,) = clickhouse.lookups
    assert (lookup["request_id"], lookup["start_ms"]) == ("req-1", 0)
    assert lookup["end_ms"] > _WRITTEN_AT_MS


@pytest.mark.parametrize(
    "error", [None, RuntimeError("ClickHouse query failed with HTTP status 500")], ids=["miss", "error"]
)
@pytest.mark.usefixtures("reads_from_clickhouse")
def test_detail_falls_through_to_postgres_when_clickhouse_has_no_answer(
    client: TestClient, clickhouse: FakeClickHouse, postgres: FakePostgres, error: Exception | None
) -> None:
    clickhouse.error = error
    response: Final = _get(client, "/spend/logs/ui/postgres-row")
    assert response.status_code == 200, response.text
    assert response.json()["messages"] == [{"role": "user", "content": "from postgres"}]
    assert len(clickhouse.lookups) == 1


@pytest.mark.parametrize(
    ("setting", "caller"),
    [
        pytest.param(False, _ADMIN, id="setting-off"),
        pytest.param(True, _INTERNAL_USER, id="internal-user"),
        pytest.param(True, _ADMIN_KEY_WITHOUT_SPEND_ROUTES, id="admin-reading-as-key"),
    ],
)
def test_detail_outside_the_gate_never_asks_clickhouse(
    client: TestClient,
    clickhouse: FakeClickHouse,
    postgres: FakePostgres,
    monkeypatch: pytest.MonkeyPatch,
    setting: bool,
    caller: UserAPIKeyAuth,
) -> None:
    monkeypatch.setattr(ps, "general_settings", {"read_spend_logs_from_clickhouse": setting})
    clickhouse.payloads = [{"request_id": "req-1", "messages": '"from clickhouse"', "response": ""}]
    response: Final = _get(client, "/spend/logs/ui/postgres-row", caller)
    assert response.status_code == 200, response.text
    assert response.json()["messages"] == [{"role": "user", "content": "from postgres"}]
    assert clickhouse.calls == 0
    assert len(postgres.statements) > 0


def test_setting_is_a_boolean_toggle_in_the_general_settings_list(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_table: Final = AsyncMock()
    config_table.find_first.return_value = None
    prisma: Final = AsyncMock()
    prisma.db.litellm_config = config_table
    monkeypatch.setattr(ps, "prisma_client", prisma)
    response: Final = _get(client, "/config/list", config_type="general_settings")
    assert response.status_code == 200, response.text
    fields: Final = {item["field_name"]: item for item in response.json()}
    assert fields["read_spend_logs_from_clickhouse"]["field_type"] == "Boolean"
    assert "ClickHouse spend_logs" in fields["read_spend_logs_from_clickhouse"]["field_description"]


@pytest.mark.parametrize(
    ("path", "params", "reads"),
    [
        pytest.param("/spend/logs/ui", {"search": "chat"}, 1, id="search"),
        pytest.param("/spend/logs/ui", {"group_by_session": False}, 1, id="not-grouped"),
        pytest.param("/spend/logs/v2", {}, 0, id="v2"),
    ],
)
@pytest.mark.usefixtures("reads_from_clickhouse", "postgres")
def test_requests_of_a_session_carry_its_totals_on_the_logs_page_alone(
    client: TestClient, clickhouse: FakeClickHouse, path: str, params: Mapping[str, object], reads: int
) -> None:
    clickhouse.rows = [_clickhouse_row("req-1", session_id="chat"), _clickhouse_row("req-2", session_id="")]
    clickhouse.session_rows = [_session_row("req-9", "chat", session_total_count="3", session_total_spend=1.5)]
    body: Final = _get(client, path, **_WINDOW, **params).json()
    assert [(row["session_total_count"], row.get("session_total_spend")) for row in body["data"]] == [
        (3, 1.5) if reads else (1, None),
        (1, None),
    ]
    assert [(read["picked_sessions"], read["picked_api_keys"]) for read in clickhouse.picked] == [
        (("chat",), ("key-hash",))
    ] * reads


_MINUTE_MS: Final = 60_000
_DAY_MS: Final = 86_400_000
_END_MS: Final = 1_700_006_400_000
_SLICED_START_MS: Final = _END_MS - _DAY_MS
_WHOLE: Final = (_SLICED_START_MS, _END_MS)
_EPOCH: Final = datetime.fromtimestamp(0, tz=timezone.utc)
_START: Final = _EPOCH + timedelta(milliseconds=_SLICED_START_MS)
_END: Final = _EPOCH + timedelta(milliseconds=_END_MS)
_AFTER_THE_WINDOW: Final = _END + timedelta(days=1)
_WIDTHS: Final = (84_375, 337_500, 1_350_000, 5_400_000, 21_600_000)
_NEWEST: Final = (*((_END_MS - width, _END_MS) for width in _WIDTHS), _WHOLE)
_OLDEST: Final = (*((_SLICED_START_MS, _SLICED_START_MS + width) for width in _WIDTHS), _WHOLE)
_Window = tuple[int, int]
_SESSIONS_OF_ONE_REQUEST: Final = {"request_id": "new-1", "group_by_session": True}


def _log(
    request_id: str, start_ms: int, session_id: str = "", api_key: str = "key-1", spend: float = 1.0
) -> Mapping[str, object]:
    return {
        "request_id": request_id,
        "start_ms": start_ms,
        "session_id": session_id,
        "api_key": api_key,
        "spend": spend,
        "status": "success",
    }


def _ms(value: object) -> int:
    assert isinstance(value, int)
    return value


def _window(params: Mapping[str, object]) -> _Window:
    return _ms(params["start_ms"]), _ms(params["end_ms"])


def _pair(log: Mapping[str, object]) -> tuple[str, str]:
    return str(log["session_id"] or log["request_id"]), str(log["api_key"])


def _session(members: Sequence[Mapping[str, object]]) -> Mapping[str, object]:
    return {
        **max(members, key=lambda log: (_ms(log["start_ms"]), str(log["request_id"]))),
        "last_activity_ms": max(_ms(log["start_ms"]) for log in members),
        "session_total_count": len(members),
        "session_total_spend": sum(float(str(log["spend"])) for log in members),
    }


def _position(session: Mapping[str, object]) -> tuple[int, str, str]:
    return (_ms(session["last_activity_ms"]), *_pair(session))


def _pick(session: Mapping[str, object]) -> Mapping[str, object]:
    """What the statement that picks a page of sessions returns of one."""
    session_key, api_key = _pair(session)
    return {
        "session_key": session_key,
        "session_api_key": api_key,
        "last_activity_ms": session["last_activity_ms"],
        "session_total_spend": session["session_total_spend"],
        "blank": int(not session["session_id"]),
    }


@dataclass
class StoredLogs:
    """Answers each read from the logs it holds as the ClickHouse statements do, and records every read's window."""

    logs: Sequence[Mapping[str, object]] = ()
    page_reads: list[_Window] = field(default_factory=list)
    count_reads: list[_Window] = field(default_factory=list)
    session_reads: list[_Window] = field(default_factory=list)
    session_count_reads: list[_Window] = field(default_factory=list)
    picked_reads: list[tuple[_Window, tuple[tuple[str, str], ...]]] = field(default_factory=list)
    vanished: Sequence[tuple[str, str]] = ()
    picked_models: list[str] = field(default_factory=list)

    def _in_window(self, params: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
        start_ms, end_ms = _window(params)
        return [log for log in self.logs if start_ms <= _ms(log["start_ms"]) <= end_ms]

    def _within(self, params: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
        """The logs inside the window that the ``model`` filter, the one filter this storage honors, keeps."""
        return [log for log in self._in_window(params) if params["model"] in ("", log.get("model"))]

    def _sessions(self, params: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
        within: Final = self._within(params)
        return [
            _session([log for log in within if _pair(log) == pair]) for pair in sorted({_pair(log) for log in within})
        ]

    async def list_spend_logs(
        self, params: Mapping[str, object], *, descending: bool
    ) -> Sequence[Mapping[str, object]]:
        self.page_reads.append(_window(params))
        by_id: Final = sorted(self._within(params), key=lambda log: str(log["request_id"]))
        ordered: Final = sorted(by_id, key=lambda log: _ms(log["start_ms"]), reverse=descending)
        return ordered[_ms(params["offset"]) :][: _ms(params["limit"])]

    async def count_spend_logs(self, params: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
        self.count_reads.append(_window(params))
        return [{"total": str(min(len(self._within(params)), _ms(params["limit"])))}]

    async def list_spend_log_sessions(
        self, params: Mapping[str, object], *, descending: bool
    ) -> Sequence[Mapping[str, object]]:
        self.session_reads.append(_window(params))
        cursor: Final = (_ms(params["cursor_ms"]), str(params["cursor_session"]), str(params["cursor_api_key"]))
        ordered: Final = sorted(self._sessions(params), key=_position, reverse=descending)
        after: Final = [
            session
            for session in ordered
            if not params["has_cursor"] or (_position(session) < cursor if descending else _position(session) > cursor)
        ]
        return [_pick(session) for session in after[_ms(params["offset"]) :][: _ms(params["limit"])]]

    async def list_picked_spend_log_sessions(self, params: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
        sessions, api_keys = params["picked_sessions"], params["picked_api_keys"]
        assert isinstance(sessions, tuple)
        assert isinstance(api_keys, tuple)
        picked: Final = tuple(zip(sessions, api_keys, strict=True))
        self.picked_reads.append((_window(params), picked))
        self.picked_models.append(str(params["model"]))
        requests: Final = params["picked_requests"]
        assert isinstance(requests, tuple)
        in_window: Final = self._in_window(params)
        return [
            {**session, "session_total_count": sum(_pair(log) == _pair(session) for log in in_window)}
            for session in reversed(self._sessions(params))
            if _pair(session) in picked
            and _pair(session) not in self.vanished
            and (session["session_id"] or session["request_id"] in requests)
        ]

    async def count_spend_log_sessions(self, params: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
        self.session_count_reads.append(_window(params))
        return [{"total": str(min(len(self._sessions(params)), _ms(params["limit"])))}]

    async def spend_log_payload(self, params: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
        raise AssertionError(params)


def _request(**overrides: object) -> SpendLogListRequest:
    return SpendLogListRequest(**{"page": 1, "page_size": 3, "count_cap": 5, "start": _START, "end": _END, **overrides})


def _read(stored: StoredLogs, request: SpendLogListRequest, now: datetime = _AFTER_THE_WINDOW) -> Mapping[str, object]:
    return asyncio.run(list_spend_logs(request, storage=stored, now=now))


def _ids(body: Mapping[str, object]) -> Sequence[object]:
    data: Final = body["data"]
    assert isinstance(data, list)
    return [row["request_id"] for row in data]


@pytest.mark.parametrize(
    ("span_ms", "widths"),
    [
        pytest.param(4 * _MINUTE_MS - 1, (), id="under-four-minutes-is-read-at-once"),
        pytest.param(4 * _MINUTE_MS, (_MINUTE_MS,), id="four-minutes-starts-with-its-last-minute"),
        pytest.param(16 * _MINUTE_MS, (_MINUTE_MS, 4 * _MINUTE_MS), id="each-slice-is-four-times-the-one-before"),
        pytest.param(_DAY_MS, _WIDTHS, id="a-day"),
        pytest.param(
            30 * _DAY_MS,
            (158_203, 632_812, 2_531_250, 10_125_000, 40_500_000, 162_000_000, 648_000_000),
            id="thirty-days-grow-seven-times",
        ),
        pytest.param(
            60 * _DAY_MS,
            (316_406, 1_265_625, 5_062_500, 20_250_000, 81_000_000, 324_000_000, 1_296_000_000),
            id="sixty-days-grow-seven-times-too",
        ),
        pytest.param(0, (), id="empty-window"),
        pytest.param(-_DAY_MS, (), id="window-that-ends-before-it-starts"),
    ],
)
def test_window_is_read_in_slices_that_quadruple_up_to_the_whole_window(span_ms: int, widths: Sequence[int]) -> None:
    end_ms: Final = 1_000_000_000 + span_ms
    whole: Final = (1_000_000_000, end_ms)
    assert slices(*whole, end_ms, newest_first=True) == (*((end_ms - width, end_ms) for width in widths), whole)
    assert slices(*whole, end_ms, newest_first=False) == (
        *((1_000_000_000, 1_000_000_000 + width) for width in widths),
        whole,
    )


def test_newest_slices_are_measured_back_from_where_rows_are_expected_and_keep_the_window_end() -> None:
    assert slices(0, 10 * _DAY_MS, 16 * _MINUTE_MS, newest_first=True) == (
        (15 * _MINUTE_MS, 10 * _DAY_MS),
        (12 * _MINUTE_MS, 10 * _DAY_MS),
        (0, 10 * _DAY_MS),
    )


def test_page_the_newest_slice_fills_is_read_from_that_slice_alone() -> None:
    stored: Final = StoredLogs(
        [
            _log("old", _SLICED_START_MS + 5),
            *(_log(f"new-{index}", _NEWEST[0][0] + index) for index in range(6)),
        ]
    )
    body: Final = _read(stored, _request())
    assert _ids(body) == ["new-5", "new-4", "new-3"]
    assert (body["total"], body["total_is_capped"]) == (5, True)
    assert (stored.page_reads, stored.count_reads) == ([_NEWEST[0]], [_NEWEST[0]])


def test_page_and_count_the_sized_slice_does_not_settle_read_the_whole_window_next() -> None:
    stored: Final = StoredLogs(
        [
            *(_log(f"first-{index}", _END_MS - index) for index in range(2)),
            _log("third", _NEWEST[2][0]),
            *(_log(f"fourth-{index}", _NEWEST[3][0] + index) for index in range(3)),
        ]
    )
    body: Final = _read(stored, _request())
    assert _ids(body) == ["first-0", "first-1", "third"]
    assert (body["total"], body["total_is_capped"]) == (5, True)
    assert stored.page_reads == [_NEWEST[0], _NEWEST[1], _WHOLE]
    assert stored.count_reads == [_NEWEST[0], _NEWEST[2], _WHOLE]


def test_slice_holding_exactly_the_cap_does_not_settle_the_count() -> None:
    stored: Final = StoredLogs(
        [*(_log(f"new-{index}", _END_MS - index) for index in range(5)), _log("old", _SLICED_START_MS)]
    )
    body: Final = _read(stored, _request())
    assert (body["total"], body["total_is_capped"]) == (5, True)
    assert stored.count_reads == [_NEWEST[0], _NEWEST[1], _WHOLE]


def test_window_whose_newest_slice_is_empty_is_read_whole_next() -> None:
    stored: Final = StoredLogs(
        [_log("only", _SLICED_START_MS), _log("before", _SLICED_START_MS - 1), _log("after", _END_MS + 1)]
    )
    body: Final = _read(stored, _request())
    assert _ids(body) == ["only"]
    assert (body["total"], body["total_is_capped"]) == (1, False)
    assert (stored.page_reads, stored.count_reads) == ([_NEWEST[0], _WHOLE], [_NEWEST[0], _WHOLE])


def test_oldest_first_page_grows_from_the_start_of_the_window() -> None:
    stored: Final = StoredLogs(
        [_log("a", _SLICED_START_MS), _log("b", _OLDEST[0][1]), _log("c", _OLDEST[1][1]), _log("d", _END_MS)]
    )
    body: Final = _read(stored, _request(sort_order="asc"))
    assert _ids(body) == ["a", "b", "c"]
    assert (stored.page_reads, stored.count_reads) == (list(_OLDEST[:2]), [_NEWEST[0], _NEWEST[2], _WHOLE])


def test_later_page_needs_a_slice_that_holds_the_pages_before_it() -> None:
    stored: Final = StoredLogs(
        [*(_log(f"new-{index}", _END_MS - index) for index in range(5)), _log("old", _NEWEST[1][0])]
    )
    assert _ids(_read(stored, _request(page=2))) == ["new-3", "new-4", "old"]
    assert stored.page_reads == list(_NEWEST[:2])


def test_window_ending_in_the_future_is_sliced_back_from_now() -> None:
    now_ms: Final = _SLICED_START_MS + 16 * _MINUTE_MS
    stored: Final = StoredLogs([*(_log(f"new-{index}", now_ms - index) for index in range(6)), _log("skewed", _END_MS)])
    body: Final = _read(stored, _request(), now=_EPOCH + timedelta(milliseconds=now_ms))
    assert _ids(body) == ["skewed", "new-0", "new-1"]
    assert stored.page_reads == [(now_ms - _MINUTE_MS, _END_MS)]


@pytest.mark.parametrize("grouped", [False, True], ids=["requests", "sessions"])
@pytest.mark.parametrize("overrides", [{}, {"search": "needle"}, {"team_id": "team-1"}, {"user_id": "user-1"}])
def test_filtered_page_is_read_in_slices(grouped: bool, overrides: Mapping[str, object]) -> None:
    stored: Final = StoredLogs([_log(f"new-{index}", _END_MS - index) for index in range(9)])
    _read(stored, _request(group_by_session=grouped, **overrides))
    assert stored.page_reads + stored.session_reads == [_NEWEST[0]]
    assert stored.count_reads + stored.session_count_reads == [_NEWEST[0]]


def test_sessions_of_a_window_ending_in_the_future_are_sliced_back_from_now() -> None:
    now_ms: Final = _SLICED_START_MS + 16 * _MINUTE_MS
    stored: Final = StoredLogs([_log(f"new-{index}", now_ms - index) for index in range(6)])
    body: Final = _read(stored, _request(group_by_session=True), now=_EPOCH + timedelta(milliseconds=now_ms))
    assert _ids(body) == ["new-0", "new-1", "new-2"]
    assert stored.session_reads == [(now_ms - _MINUTE_MS, _END_MS)]
    assert stored.session_count_reads == [(now_ms - _MINUTE_MS, _END_MS)]


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"sort_by": "spend"}, id="another-sort"),
        pytest.param({"sort_by": "spend", "group_by_session": True}, id="sessions-in-another-sort"),
        pytest.param({"sort_order": "asc", "group_by_session": True}, id="sessions-oldest-first"),
    ],
)
def test_page_out_of_newest_first_order_reads_the_whole_window_and_its_count_is_still_sliced(
    overrides: Mapping[str, object],
) -> None:
    stored: Final = StoredLogs([_log(f"new-{index}", _END_MS - index, spend=float(index)) for index in range(9)])
    body: Final = _read(stored, _request(**overrides))
    assert body["total_is_capped"] is True
    assert stored.page_reads + stored.session_reads == [_WHOLE]
    assert stored.count_reads + stored.session_count_reads == [_NEWEST[0]]
    assert [window for window, _ in stored.picked_reads] == [_WHOLE] * bool(overrides.get("group_by_session"))


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"request_id": "new-1"}, id="one-request"),
        pytest.param({"search": "new-1", "search_all_time": True}, id="search-at-any-time"),
        pytest.param({"status_filter": "success", "group_by_session": True}, id="sessions-by-outcome"),
        pytest.param(_SESSIONS_OF_ONE_REQUEST, id="sessions-of-one-request"),
    ],
)
def test_read_no_slice_can_settle_is_one_statement_each_for_page_and_count(overrides: Mapping[str, object]) -> None:
    stored: Final = StoredLogs([_log(f"new-{index}", _END_MS - index, "chat") for index in range(9)])
    _read(stored, _request(**overrides))
    assert stored.page_reads + stored.session_reads == [_WHOLE]
    assert stored.count_reads + stored.session_count_reads == [_WHOLE]
    assert [window for window, _ in stored.picked_reads] == [_WHOLE] * bool(overrides.get("group_by_session"))


def test_read_without_a_window_is_not_sliced() -> None:
    stored: Final = StoredLogs([_log(f"new-{index}", _END_MS - index) for index in range(9)])
    body: Final = _read(stored, _request(start=None, end=None), now=_END)
    assert _ids(body) == ["new-0", "new-1", "new-2"]
    assert (stored.page_reads, stored.count_reads) == ([(0, _END_MS + _DAY_MS)], [(0, _END_MS + _DAY_MS)])


def test_sessions_picked_from_a_slice_are_totalled_over_the_whole_window() -> None:
    stored: Final = StoredLogs(
        [
            _log("chat-old", _SLICED_START_MS, "chat", spend=2.0),
            _log("chat-new", _END_MS - 1, "chat", spend=0.5),
            _log("lone", _END_MS - 2),
            _log("other-key", _END_MS - 3, "chat", "key-2"),
            _log("agent", _END_MS - 4, "agent"),
            _log("older", _NEWEST[1][0], "older"),
        ]
    )
    body: Final = _read(stored, _request(group_by_session=True))
    data: Final = body["data"]
    assert isinstance(data, list)
    assert _ids(body) == ["chat-new", "lone", "other-key"]
    assert (data[0]["session_total_count"], data[0]["session_total_spend"]) == (2, 2.5)
    assert (body["has_more"], body["next_session_cursor"]) == (True, f"{_END_MS - 3}|key-2|chat")
    assert stored.session_reads == [_NEWEST[0]]
    assert stored.picked_reads == [(_WHOLE, (("chat", "key-1"), ("lone", "key-1"), ("chat", "key-2")))]


def test_slice_holding_exactly_a_page_of_sessions_does_not_settle_the_page() -> None:
    stored: Final = StoredLogs(
        [*(_log(f"new-{index}", _END_MS - index) for index in range(3)), _log("old", _SLICED_START_MS)]
    )
    body: Final = _read(stored, _request(group_by_session=True))
    assert (_ids(body), body["has_more"]) == (["new-0", "new-1", "new-2"], True)
    assert stored.session_reads == [_NEWEST[0], _NEWEST[1], _WHOLE]
    assert [window for window, _ in stored.picked_reads] == [_WHOLE]


def test_sessions_picked_from_the_whole_window_are_read_whole_by_name_once() -> None:
    stored: Final = StoredLogs([_log("a", _END_MS, "chat"), _log("b", _SLICED_START_MS, "chat")])
    body: Final = _read(stored, _request(group_by_session=True))
    data: Final = body["data"]
    assert isinstance(data, list)
    assert (_ids(body), data[0]["session_total_count"], body["has_more"]) == (["a"], 2, False)
    assert stored.session_reads == stored.session_count_reads == [_NEWEST[0], _NEWEST[2], _WHOLE]
    assert stored.picked_reads == [(_WHOLE, (("chat", "key-1"),))]


def test_session_count_settles_on_the_slice_sized_from_what_the_newest_slice_held() -> None:
    stored: Final = StoredLogs(
        [
            *(_log(f"new-{index}", _END_MS - index) for index in range(2)),
            *(_log(f"older-{index}", _NEWEST[2][0] + index) for index in range(4)),
        ]
    )
    body: Final = _read(stored, _request(group_by_session=True))
    assert (body["total"], body["total_is_capped"]) == (5, True)
    assert stored.session_count_reads == [_NEWEST[0], _NEWEST[2]]


@pytest.mark.parametrize("grouped", [False, True], ids=["requests", "sessions"])
@pytest.mark.parametrize("sort_order", ["desc", "asc"])
@pytest.mark.parametrize("every_ms", [_MINUTE_MS // 2, 5 * _MINUTE_MS, 6 * 60 * _MINUTE_MS, 20 * _DAY_MS])
def test_window_of_any_length_is_read_in_at_most_three_statements_each_for_page_and_count(
    grouped: bool, sort_order: str, every_ms: int
) -> None:
    start_ms: Final = _END_MS - 30 * _DAY_MS
    logs: Final = [_log(f"log-{at_ms}", at_ms) for at_ms in range(_END_MS, start_ms, -every_ms)][:2000]
    stored: Final = StoredLogs(logs)
    request: Final = _request(
        start=_EPOCH + timedelta(milliseconds=start_ms),
        group_by_session=grouped,
        sort_order=sort_order,
        page_size=50,
        count_cap=10_000,
    )
    assert len(slices(start_ms, _END_MS, _END_MS, newest_first=True)) == 8
    body: Final = _read(stored, request)
    assert len(stored.page_reads + stored.session_reads) <= 3
    assert len(stored.count_reads + stored.session_count_reads) <= 3
    in_order: Final = logs if sort_order == "desc" else logs[::-1]
    assert (_ids(body), body["total"]) == ([log["request_id"] for log in in_order[:50]], len(logs))


def test_cursor_page_is_sliced_back_from_the_cursor_to_the_window_end() -> None:
    cursor_ms: Final = _SLICED_START_MS + 16 * _MINUTE_MS
    stored: Final = StoredLogs(
        [
            _log("shown-before", _END_MS, "shown"),
            _log("shown-before-old", cursor_ms - 5, "shown"),
            _log("at-cursor", cursor_ms, "cursor"),
            *(_log(f"next-{index}", cursor_ms - 1 - index) for index in range(4)),
        ]
    )
    body: Final = _read(stored, _request(group_by_session=True, session_cursor=f"{cursor_ms}|key-1|cursor"))
    assert _ids(body) == ["next-0", "next-1", "next-2"]
    assert stored.session_reads == [(cursor_ms - _MINUTE_MS, _END_MS)]
    assert [window for window, _ in stored.picked_reads] == [_WHOLE]


def test_cursor_past_the_window_end_is_sliced_back_from_the_window_end() -> None:
    stored: Final = StoredLogs([_log(f"new-{index}", _END_MS - index) for index in range(6)])
    body: Final = _read(stored, _request(group_by_session=True, session_cursor=f"{_END_MS + 5}|key-1|zzz"))
    assert _ids(body) == ["new-0", "new-1", "new-2"]
    assert stored.session_reads == [_NEWEST[0]]


@pytest.mark.parametrize(
    ("gone", "shown"),
    [
        pytest.param("new-1", ["new-0", "new-2"], id="on-the-page"),
        pytest.param("new-3", ["new-0", "new-1", "new-2"], id="one-past-the-page"),
    ],
)
def test_picked_session_that_is_gone_when_read_whole_leaves_the_page_but_not_the_paging(
    gone: str, shown: Sequence[str]
) -> None:
    stored: Final = StoredLogs(
        [_log(f"new-{index}", _END_MS - index) for index in range(5)], vanished=[(gone, "key-1")]
    )
    body: Final = _read(stored, _request(group_by_session=True))
    assert (_ids(body), body["has_more"], body["next_session_cursor"]) == (shown, True, f"{_END_MS - 2}|key-1|new-2")
    assert [pairs for _, pairs in stored.picked_reads] == [(("new-0", "key-1"), ("new-1", "key-1"), ("new-2", "key-1"))]


def _chat() -> StoredLogs:
    """A session of three requests inside the window and one before it, one of them from ``gpt``."""
    return StoredLogs(
        [
            {**_log("chat-before", _SLICED_START_MS - 1, "chat"), "model": "gpt"},
            {**_log("chat-1", _END_MS - 3, "chat", spend=0.5), "model": "gpt"},
            {**_log("chat-2", _END_MS - 2, "chat"), "model": "claude"},
            {**_log("chat-3", _END_MS - 1, "chat"), "model": "claude"},
            {**_log("lone", _END_MS - 4), "model": "gpt"},
        ]
    )


def test_filter_that_keeps_one_request_of_a_session_still_counts_the_session_inside_the_window() -> None:
    stored: Final = _chat()
    body: Final = _read(stored, _request(group_by_session=True, model="gpt"))
    data: Final = body["data"]
    assert isinstance(data, list)
    assert [(row["request_id"], row["session_total_count"], row.get("session_total_spend")) for row in data] == [
        ("chat-1", 3, 0.5),
        ("lone", 1, None),
    ]
    assert stored.picked_reads == [(_WHOLE, (("chat", "key-1"), ("lone", "key-1")))]
    assert stored.picked_models == ["gpt"]


@pytest.mark.parametrize(
    "overrides",
    [{}, {"status_filter": "success"}, {"sort_by": "spend"}, {"span_call_types": {"agent": ("asend_message",)}}],
)
def test_sessions_are_counted_by_the_one_read_by_name(overrides: Mapping[str, object]) -> None:
    stored: Final = _chat()
    body: Final = _read(stored, _request(group_by_session=True, page_size=10, **overrides))
    data: Final = body["data"]
    assert isinstance(data, list)
    assert [row["session_total_count"] for row in data] == [3, 1]
    assert len(stored.picked_reads) == 1


def test_filtered_page_of_requests_without_sessions_reads_them_by_request_id() -> None:
    stored: Final = StoredLogs([{**_log("lone", _END_MS - 4), "model": "gpt"}])
    assert _ids(_read(stored, _request(group_by_session=True, model="gpt"))) == ["lone"]
    assert [pairs for _, pairs in stored.picked_reads] == [(("lone", "key-1"),)]


def test_filtered_session_gone_when_read_whole_leaves_the_page() -> None:
    stored: Final = StoredLogs(_chat().logs, vanished=[("chat", "key-1")])
    assert _ids(_read(stored, _request(group_by_session=True, model="gpt"))) == ["lone"]


def _counts_and_spend(body: Mapping[str, object]) -> Sequence[tuple[object, object, object]]:
    data: Final = body["data"]
    assert isinstance(data, list)
    return [(row["request_id"], row["session_total_count"], row.get("session_total_spend")) for row in data]


def test_page_of_requests_shows_each_request_with_the_totals_of_its_session_inside_the_window() -> None:
    stored: Final = _chat()
    body: Final = _read(stored, _request(session_totals=True, page_size=10, model="claude", status_filter="success"))
    assert _counts_and_spend(body) == [("chat-3", 3, 2.5), ("chat-2", 3, 2.5)]
    assert stored.picked_reads == [(_WHOLE, (("chat", "key-1"),))]
    assert stored.picked_models == [""]


def test_request_without_a_session_on_a_page_of_requests_counts_as_one_with_no_totals() -> None:
    stored: Final = _chat()
    body: Final = _read(stored, _request(session_totals=True, page_size=10))
    assert _counts_and_spend(body)[-1] == ("lone", 1, None)
    assert [pairs for _, pairs in stored.picked_reads] == [(("chat", "key-1"),)]


def test_search_that_reads_any_time_totals_the_sessions_of_its_requests_over_all_time() -> None:
    stored: Final = _chat()
    body: Final = _read(
        stored, _request(session_totals=True, page_size=10, search="chat", search_all_time=True), now=_END
    )
    assert _counts_and_spend(body)[0] == ("chat-3", 4, 3.5)
    assert [window for window, _ in stored.picked_reads] == [(0, _END_MS + _DAY_MS)]


def test_search_inside_the_window_totals_sessions_inside_the_window() -> None:
    stored: Final = _chat()
    body: Final = _read(stored, _request(session_totals=True, page_size=10, search="chat"))
    assert _counts_and_spend(body)[0] == ("chat-3", 3, 2.5)
    assert [window for window, _ in stored.picked_reads] == [_WHOLE]


def test_page_of_requests_not_asked_for_session_totals_is_one_read() -> None:
    stored: Final = _chat()
    body: Final = _read(stored, _request(page_size=10))
    assert _counts_and_spend(body)[0] == ("chat-3", 1, None)
    assert stored.picked_reads == []


def test_page_of_requests_without_sessions_reads_no_session_totals() -> None:
    stored: Final = StoredLogs([_log("lone", _END_MS - 4)])
    assert _counts_and_spend(_read(stored, _request(session_totals=True))) == [("lone", 1, None)]
    assert stored.picked_reads == []


def test_request_whose_session_is_gone_when_totalled_counts_as_one() -> None:
    stored: Final = StoredLogs(_chat().logs, vanished=[("chat", "key-1")])
    body: Final = _read(stored, _request(session_totals=True, page_size=10))
    assert _counts_and_spend(body)[0] == ("chat-3", 1, None)


@dataclass
class NeverAnswers(StoredLogs):
    async def list_spend_logs(
        self, params: Mapping[str, object], *, descending: bool
    ) -> Sequence[Mapping[str, object]]:
        await asyncio.Event().wait()
        return await super().list_spend_logs(params, descending=descending)

    async def list_spend_log_sessions(
        self, params: Mapping[str, object], *, descending: bool
    ) -> Sequence[Mapping[str, object]]:
        await asyncio.Event().wait()
        return await super().list_spend_log_sessions(params, descending=descending)


@pytest.mark.parametrize("grouped", [False, True])
def test_read_that_outlasts_its_budget_is_a_503(monkeypatch: pytest.MonkeyPatch, grouped: bool) -> None:
    monkeypatch.setattr(clickhouse_spend_logs, "_READ_BUDGET_SECONDS", 0.01)
    with pytest.raises(ProxyException) as raised:
        _read(NeverAnswers(), _request(group_by_session=grouped))
    assert raised.value.code == "503"


class SlicesNeverAnswer(StoredLogs):
    """Answers a statement over the whole window, and never answers one over a part of it."""

    async def _whole_or_never(self, params: Mapping[str, object]) -> None:
        if _window(params) != _WHOLE:
            await asyncio.Event().wait()

    async def list_spend_logs(
        self, params: Mapping[str, object], *, descending: bool
    ) -> Sequence[Mapping[str, object]]:
        await self._whole_or_never(params)
        return await super().list_spend_logs(params, descending=descending)

    async def count_spend_logs(self, params: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
        await self._whole_or_never(params)
        return await super().count_spend_logs(params)

    async def list_spend_log_sessions(
        self, params: Mapping[str, object], *, descending: bool
    ) -> Sequence[Mapping[str, object]]:
        await self._whole_or_never(params)
        return await super().list_spend_log_sessions(params, descending=descending)

    async def count_spend_log_sessions(self, params: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
        await self._whole_or_never(params)
        return await super().count_spend_log_sessions(params)


@pytest.mark.parametrize("grouped", [False, True], ids=["requests", "sessions"])
def test_slices_that_do_not_answer_within_their_allowance_are_raced_by_the_whole_window(
    monkeypatch: pytest.MonkeyPatch, grouped: bool
) -> None:
    monkeypatch.setattr(clickhouse_spend_logs, "_SLICING_SECONDS", 0.01)
    logs: Final = [
        *(_log(f"new-{index}", _END_MS - index) for index in range(2)),
        *(_log(f"older-{index}", _NEWEST[2][0] + index) for index in range(4)),
    ]
    stored: Final = SlicesNeverAnswer(logs)
    body: Final = _read(stored, _request(group_by_session=grouped))
    assert (_ids(body), body["total"], body["total_is_capped"]) == (["new-0", "new-1", "older-3"], 5, True)
    assert stored.page_reads + stored.session_reads == [_WHOLE]
    assert stored.count_reads + stored.session_count_reads == [_WHOLE]


@dataclass
class WholeWindowNeverAnswers(StoredLogs):
    """Answers a statement over part of the window after ``slice_seconds``, and never answers one over the whole
    window, recording every read that was cancelled while it waited."""

    slice_seconds: float = 0.0
    cancelled: list[_Window] = field(default_factory=list)

    async def _part_late_or_never(self, params: Mapping[str, object]) -> None:
        try:
            await asyncio.sleep(self.slice_seconds) if _window(params) != _WHOLE else await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled.append(_window(params))
            raise

    async def list_spend_logs(
        self, params: Mapping[str, object], *, descending: bool
    ) -> Sequence[Mapping[str, object]]:
        await self._part_late_or_never(params)
        return await super().list_spend_logs(params, descending=descending)

    async def count_spend_logs(self, params: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
        await self._part_late_or_never(params)
        return await super().count_spend_logs(params)

    async def list_spend_log_sessions(
        self, params: Mapping[str, object], *, descending: bool
    ) -> Sequence[Mapping[str, object]]:
        await self._part_late_or_never(params)
        return await super().list_spend_log_sessions(params, descending=descending)

    async def count_spend_log_sessions(self, params: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
        await self._part_late_or_never(params)
        return await super().count_spend_log_sessions(params)


@pytest.mark.parametrize("grouped", [False, True], ids=["requests", "sessions"])
def test_slices_that_answer_after_their_allowance_still_answer_and_stop_the_whole_window_read(
    monkeypatch: pytest.MonkeyPatch, grouped: bool
) -> None:
    monkeypatch.setattr(clickhouse_spend_logs, "_SLICING_SECONDS", 0.01)
    stored: Final = WholeWindowNeverAnswers(
        [*(_log(f"new-{index}", _END_MS - index) for index in range(6)), _log("old", _SLICED_START_MS)],
        slice_seconds=0.05,
    )
    body: Final = _read(stored, _request(group_by_session=grouped))
    assert (_ids(body), body["total"], body["total_is_capped"]) == (["new-0", "new-1", "new-2"], 5, True)
    assert stored.page_reads + stored.session_reads == [_NEWEST[0]]
    assert stored.count_reads + stored.session_count_reads == [_NEWEST[0]]
    assert stored.cancelled == [_WHOLE, _WHOLE]


@dataclass
class SlicesAnswerLast(StoredLogs):
    """Answers a statement over the whole window at once and one over part of it after ``slice_seconds``, recording
    every read that was cancelled while it waited."""

    slice_seconds: float = 1.0
    cancelled: list[_Window] = field(default_factory=list)

    async def _part_late(self, params: Mapping[str, object]) -> None:
        try:
            await asyncio.sleep(self.slice_seconds if _window(params) != _WHOLE else 0.05)
        except asyncio.CancelledError:
            self.cancelled.append(_window(params))
            raise

    async def list_spend_logs(
        self, params: Mapping[str, object], *, descending: bool
    ) -> Sequence[Mapping[str, object]]:
        await self._part_late(params)
        return await super().list_spend_logs(params, descending=descending)

    async def count_spend_logs(self, params: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
        await self._part_late(params)
        return await super().count_spend_logs(params)


def test_whole_window_that_answers_first_is_the_answer_and_stops_the_slices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clickhouse_spend_logs, "_SLICING_SECONDS", 0.01)
    stored: Final = SlicesAnswerLast(
        [*(_log(f"new-{index}", _END_MS - index) for index in range(6)), _log("old", _SLICED_START_MS)]
    )
    body: Final = _read(stored, _request())
    assert (_ids(body), body["total"], body["total_is_capped"]) == (["new-0", "new-1", "new-2"], 5, True)
    assert (stored.page_reads, stored.count_reads) == ([_WHOLE], [_WHOLE])
    assert stored.cancelled == [_NEWEST[0], _NEWEST[0]]


@pytest.mark.parametrize("grouped", [False, True], ids=["requests", "sessions"])
def test_sessions_named_past_what_one_statement_takes_are_read_in_batches(
    monkeypatch: pytest.MonkeyPatch, grouped: bool
) -> None:
    monkeypatch.setattr(clickhouse_spend_logs, "_PICKED_BYTES", 44)
    stored: Final = StoredLogs([_log(f"new-{index}", _END_MS - index, f"session-{index}") for index in range(6)])
    body: Final = _read(stored, _request(group_by_session=grouped, session_totals=not grouped, page_size=5))
    assert _ids(body) == [f"new-{index}" for index in range(5)]
    assert [len(pairs) for _, pairs in stored.picked_reads] == [2, 2, 1]
    assert [pair for _, pairs in stored.picked_reads for pair in pairs] == [
        (f"session-{index}", "key-1") for index in range(5)
    ]


@dataclass
class Racing(StoredLogs):
    """Answers or fails a statement over part of the window after ``slice_seconds``, and one over the whole window
    after ``whole_seconds``."""

    slice_seconds: float = 0.05
    whole_seconds: float = 0.05
    slice_fails: bool = False
    whole_fails: bool = False

    async def _raced(self, params: Mapping[str, object]) -> None:
        whole: Final = _window(params) == _WHOLE
        await asyncio.sleep(self.whole_seconds if whole else self.slice_seconds)
        if self.whole_fails if whole else self.slice_fails:
            raise RuntimeError("ClickHouse query failed with HTTP status 500")

    async def list_spend_logs(
        self, params: Mapping[str, object], *, descending: bool
    ) -> Sequence[Mapping[str, object]]:
        await self._raced(params)
        return await super().list_spend_logs(params, descending=descending)

    async def count_spend_logs(self, params: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
        await self._raced(params)
        return await super().count_spend_logs(params)


_RACED_LOGS: Final = (*(_log(f"new-{index}", _END_MS - index) for index in range(6)), _log("old", _SLICED_START_MS))


@pytest.mark.parametrize(
    "stored",
    [
        pytest.param(Racing(_RACED_LOGS, slice_seconds=0.02, whole_seconds=0.08, slice_fails=True), id="slices-fail"),
        pytest.param(Racing(_RACED_LOGS, slice_seconds=0.08, whole_seconds=0.02, whole_fails=True), id="whole-fails"),
    ],
)
def test_race_answers_from_the_read_that_does_not_fail(monkeypatch: pytest.MonkeyPatch, stored: Racing) -> None:
    monkeypatch.setattr(clickhouse_spend_logs, "_SLICING_SECONDS", 0.01)
    body: Final = _read(stored, _request())
    assert (_ids(body), body["total"], body["total_is_capped"]) == (["new-0", "new-1", "new-2"], 5, True)


def test_race_that_both_reads_fail_is_a_503(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clickhouse_spend_logs, "_SLICING_SECONDS", 0.01)
    with pytest.raises(ProxyException) as raised:
        _read(Racing(_RACED_LOGS, slice_seconds=0.02, slice_fails=True, whole_fails=True), _request())
    assert raised.value.code == "503"


def test_names_are_measured_as_they_are_sent_and_a_name_no_field_holds_is_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(clickhouse_spend_logs, "_PICKED_BYTES", 44)
    quoted: Final = [f"'''{index}'''" for index in range(3)]
    stored: Final = StoredLogs(
        [
            *(_log(f"new-{index}", _END_MS - index, session) for index, session in enumerate(quoted)),
            _log("too-long", _END_MS - 3, "x" * 40),
        ]
    )
    body: Final = _read(stored, _request(group_by_session=True, page_size=4))
    assert _ids(body) == ["new-0", "new-1", "new-2"]
    assert [pairs for _, pairs in stored.picked_reads] == [((session, "key-1"),) for session in quoted]


def _moment(rng: random.Random) -> int:
    edge: Final = rng.choice((*(start for start, _ in _NEWEST), *(end for _, end in _OLDEST)))
    return rng.choice(
        (
            edge + rng.choice((-1, 0, 1)),
            _END_MS - rng.randrange(3 * _MINUTE_MS),
            _SLICED_START_MS + rng.randrange(3 * _MINUTE_MS),
            rng.randrange(_SLICED_START_MS - _MINUTE_MS, _END_MS + _MINUTE_MS),
        )
    )


def _random_logs(rng: random.Random) -> Sequence[Mapping[str, object]]:
    size: Final = rng.choice((0, 2, 9, 40, 120))
    sessions: Final = ("", "", *(f"session-{index}" for index in range(1 + size // 6)))
    return [
        _log(
            f"req-{index}",
            _moment(rng),
            rng.choice(sessions),
            rng.choice(("key-1", "key-2")),
            float(rng.randrange(8)),
        )
        for index in range(size)
    ]


def _pages(stored: StoredLogs, request: SpendLogListRequest, limit: int = 60) -> Sequence[Mapping[str, object]]:
    """The request's page and, where it names a next page, every page after it."""
    body: Final = _read(stored, request)
    following: Final = body.get("next_session_cursor")
    if not isinstance(following, str) or limit == 1:
        return [body]
    return [body, *_pages(stored, _request_after(request, following), limit - 1)]


def _request_after(request: SpendLogListRequest, cursor: str) -> SpendLogListRequest:
    return SpendLogListRequest(
        **{name: getattr(request, name) for name in SpendLogListRequest.__slots__ if name != "session_cursor"},
        session_cursor=cursor,
    )


@pytest.mark.parametrize("seed", range(60))
@pytest.mark.parametrize("sort_order", ["desc", "asc"])
@pytest.mark.parametrize("grouped", [False, True], ids=["requests", "sessions"])
def test_sliced_read_is_the_whole_window_read(
    monkeypatch: pytest.MonkeyPatch, seed: int, sort_order: str, grouped: bool
) -> None:
    rng: Final = random.Random(seed)
    logs: Final = _random_logs(rng)
    request: Final = _request(
        page=rng.choice((1, 1, 2, 4)),
        page_size=rng.choice((1, 3, 10)),
        count_cap=rng.choice((3, 20, 1000)),
        sort_order=sort_order,
        group_by_session=grouped,
    )
    sliced: Final = StoredLogs(logs)
    in_slices: Final = _pages(sliced, request)
    monkeypatch.setattr(clickhouse_spend_logs, "_FIRST_SLICE_MS", 2 * _DAY_MS)
    at_once: Final = StoredLogs(logs)
    assert in_slices == _pages(at_once, request)
    assert set(at_once.page_reads + at_once.count_reads + at_once.session_reads) == {_WHOLE}
    assert {window for window, _ in at_once.picked_reads} <= {_WHOLE}
