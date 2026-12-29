"""
Test that spend queries use timestamp filtering instead of date casting.

This prevents the performance issue where date casting prevents index usage.
GitHub Issue: #17487
"""

import datetime
import re
from collections.abc import Mapping, Sequence
from datetime import timezone
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest

from litellm.proxy.auth.authorization_dependencies import get_log_team_lookup
from litellm.proxy.spend_tracking.spend_tracking_utils import (
    get_spend_by_team,
    get_spend_by_team_and_customer,
)
from tests.unit.proxy.db.fake_prisma_engine import statement_timeout_error, statement_timeout_reads


@pytest.mark.asyncio
async def test_spend_query_uses_timestamp_filtering():
    """
    Test that spend queries use timestamp filtering for index optimization.

    Verifies:
    1. SQL does NOT cast the startTime column to DATE (which prevents index usage)
    2. SQL uses >= and < operators with INTERVAL for timestamp range filtering
    3. Parameters passed are datetime objects (not date objects)
    """
    # Mock prisma client
    mock_prisma = MagicMock()
    mock_query_raw = AsyncMock(return_value=[])
    statement_timeout_reads(mock_prisma, mock_query_raw)

    # Use timezone-aware datetime objects
    start_date = datetime.datetime(2024, 1, 1, tzinfo=timezone.utc)
    end_date = datetime.datetime(2024, 1, 31, tzinfo=timezone.utc)

    # Call the function
    await get_spend_by_team_and_customer(
        start_date=start_date,
        end_date=end_date,
        team_id="test_team",
        customer_id="test_customer",
        prisma_client=mock_prisma,
    )

    # Verify the query was called
    assert mock_query_raw.called, "query_raw should have been called"

    # Extract SQL and parameters
    # Prisma query_raw is called like: query_raw(sql, param1, param2, ...)
    call_args = mock_query_raw.call_args[0]
    sql = call_args[0]
    params = call_args[1:]

    # 1) SQL should NOT cast the startTime column to DATE (prevents index usage)
    assert "::date" not in sql.lower(), "SQL should not use '::date' casting which prevents index usage"
    assert "date(" not in sql.lower(), "SQL should not use DATE() function which prevents index usage"

    # 2) SQL should use timestamp-range filtering pattern for index optimization
    assert '"startTime" >=' in sql or '"startTime">=' in sql, "SQL should use >= operator for lower bound"
    assert '"startTime" <' in sql or '"startTime"<' in sql, "SQL should use < operator for upper bound"
    assert "interval '1 day'" in sql.lower(), "SQL should use INTERVAL for date arithmetic"

    # 3) Parameters should be datetime objects (not date objects)
    assert isinstance(params[0], datetime.datetime), "First parameter (start_date) should be datetime object"
    assert isinstance(params[1], datetime.datetime), "Second parameter (end_date) should be datetime object"
    assert params[0].tzinfo is not None, "start_date should be timezone-aware"
    assert params[1].tzinfo is not None, "end_date should be timezone-aware"


@pytest.mark.asyncio
async def test_global_activity_wraps_params_in_at_time_zone_utc(monkeypatch):
    """
    /global/activity must emit `AT TIME ZONE 'UTC'` around its date params
    so the date window and `date_trunc` bucketing do not depend on the DB
    session timezone. Regression guard for Issue 1.
    """
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.spend_tracking.spend_management_endpoints import (
        get_global_activity,
    )

    mock_prisma = MagicMock()
    mock_prisma.db = MagicMock()
    mock_prisma.db.query_raw = AsyncMock(return_value=[])

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma)

    auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin")

    await get_global_activity(
        start_date="2026-02-16",
        end_date="2026-02-16",
        user_api_key_dict=auth,
    )

    assert mock_prisma.db.query_raw.called, "query_raw should have been called"
    call_args = mock_prisma.db.query_raw.call_args[0]
    sql = call_args[0]
    params = call_args[1:]

    # 1) SQL must wrap both bounds in `AT TIME ZONE 'UTC'`.
    assert sql.count("AT TIME ZONE 'UTC'") >= 2, (
        "Both date bounds must be wrapped with `AT TIME ZONE 'UTC'` so that "
        "comparison against the plain-timestamp column is session-TZ-independent. "
        f"SQL was:\n{sql}"
    )

    # 2) Params must still be tz-aware UTC datetimes (preserves existing contract).
    assert isinstance(params[0], datetime.datetime)
    assert isinstance(params[1], datetime.datetime)
    assert params[0].tzinfo is not None and params[0].utcoffset() == datetime.timedelta(0)
    assert params[1].tzinfo is not None and params[1].utcoffset() == datetime.timedelta(0)


@pytest.mark.asyncio
async def test_global_activity_internal_user_wraps_params_in_at_time_zone_utc(
    monkeypatch,
):
    """
    The internal-user branch of /global/activity goes through a different
    helper (`get_global_activity_internal_user`) and has its own SQL string.
    Both branches must carry the fix. Regression guard for Issue 1.
    """
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.spend_tracking.spend_management_endpoints import (
        get_global_activity,
    )

    mock_prisma = MagicMock()
    mock_prisma.db = MagicMock()
    mock_prisma.db.query_raw = AsyncMock(return_value=[])

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma)

    auth = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="internal_user_1")

    await get_global_activity(
        start_date="2026-02-16",
        end_date="2026-02-16",
        user_api_key_dict=auth,
    )

    assert mock_prisma.db.query_raw.called
    sql = mock_prisma.db.query_raw.call_args[0][0]
    assert sql.count("AT TIME ZONE 'UTC'") >= 2, (
        f"Internal-user branch must also wrap date bounds with `AT TIME ZONE 'UTC'`. SQL was:\n{sql}"
    )


@pytest.mark.asyncio
async def test_spend_logs_ui_wraps_params_in_at_time_zone_utc(monkeypatch):
    """
    /spend/logs/ui builds its WHERE clause dynamically. The date-range
    conditions must wrap the param side with `AT TIME ZONE 'UTC'` so the
    log filter window doesn't drift with the DB session TZ. Regression
    guard for GH #22529.
    """
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.spend_tracking.spend_management_endpoints import (
        ui_view_spend_logs,
    )

    mock_prisma = MagicMock()
    mock_prisma.db = MagicMock()
    statement_timeout_reads(mock_prisma, AsyncMock(return_value=[]))
    mock_prisma.db.litellm_spendlogs = MagicMock()
    mock_prisma.db.litellm_spendlogs.count = AsyncMock(return_value=0)

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma)

    auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin")

    mock_request = MagicMock()
    mock_request.url.path = "/spend/logs/ui"

    await ui_view_spend_logs(
        log_team_lookup=await get_log_team_lookup(),
        request=mock_request,
        api_key=None,
        user_id=None,
        request_id=None,
        search=None,
        start_date="2026-02-16 00:00:00",
        end_date="2026-02-16 23:59:59",
        page=1,
        page_size=50,
        sort_by="startTime",
        sort_order="desc",
        user_api_key_dict=auth,
    )

    assert _spend_log_reads(mock_prisma).called, "query_raw should have been called"
    sql = _spend_log_reads(mock_prisma).call_args[0][0]
    assert sql.count("AT TIME ZONE 'UTC'") >= 2, (
        f"/spend/logs/ui must wrap both `startTime` bounds with `AT TIME ZONE 'UTC'`. SQL was:\n{sql}"
    )


def _spend_log_reads(mock_prisma: MagicMock) -> AsyncMock:
    """The raw reads ``/spend/logs/ui`` ran under the statement timeout."""
    return mock_prisma.read_db.tx.return_value.query_raw


def _make_ui_spend_logs_mock(count_total, page_rows):
    """
    Build a prisma mock whose first statement-timeout read (the bounded count) returns
    `count_total` and whose second read (the page data) returns
    `page_rows`.
    """
    mock_prisma = MagicMock()
    mock_prisma.db = MagicMock()
    statement_timeout_reads(mock_prisma, AsyncMock(side_effect=[[{"total_count": count_total}], page_rows]))
    mock_prisma.db.litellm_spendlogs = MagicMock()
    mock_prisma.db.litellm_spendlogs.count = AsyncMock(return_value=0)
    return mock_prisma


@pytest.mark.asyncio
async def test_spend_logs_ui_uses_bounded_count_not_full_scan(monkeypatch):
    """
    /spend/logs/ui must compute its pagination total with a bounded
    `SELECT COUNT(*) FROM (SELECT 1 ... LIMIT $cap+1)` so it never scans the
    whole time window of a huge LiteLLM_SpendLogs table (Aurora ACU spike,
    LIT-4119). It must also avoid the unbounded prisma `.count()` /
    `COUNT(*) OVER ()` full-window count that reads every matching row.
    """
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.spend_tracking.spend_management_endpoints import (
        SPEND_LOGS_PAGINATION_COUNT_CAP,
        ui_view_spend_logs,
    )

    page_rows = [
        {"request_id": "req-1", "metadata": "{}", "session_id": None},
        {"request_id": "req-2", "metadata": "{}", "session_id": None},
    ]
    mock_prisma = _make_ui_spend_logs_mock(count_total=137, page_rows=page_rows)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma)

    auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin")
    mock_request = MagicMock()
    mock_request.url.path = "/spend/logs/ui"

    response = await ui_view_spend_logs(
        log_team_lookup=await get_log_team_lookup(),
        request=mock_request,
        api_key=None,
        user_id=None,
        request_id=None,
        search=None,
        start_date="2026-02-16 00:00:00",
        end_date="2026-02-16 23:59:59",
        page=1,
        page_size=50,
        sort_by="startTime",
        sort_order="desc",
        user_api_key_dict=auth,
    )

    mock_prisma.db.litellm_spendlogs.count.assert_not_called()

    count_call = _spend_log_reads(mock_prisma).call_args_list[0]
    count_sql = count_call[0][0]
    assert "COUNT(*) OVER ()" not in count_sql
    assert "LIMIT" in count_sql and "FROM (" in count_sql, (
        f"the total must come from a bounded subquery count, not a full-window scan. SQL was:\n{count_sql}"
    )
    assert count_call[0][-1] == SPEND_LOGS_PAGINATION_COUNT_CAP + 1, "the bounded count must probe at most cap+1 rows"

    page_sql = _spend_log_reads(mock_prisma).call_args_list[1][0][0]
    assert "COUNT(*) OVER ()" not in page_sql, (
        f"the page query must not carry a window count that forces a full-window scan. SQL was:\n{page_sql}"
    )
    assert "GROUP BY" not in count_sql and "DISTINCT ON" not in page_sql, (
        "without group_by_session the endpoint must keep raw per-call pagination"
    )

    assert response["total"] == 137
    assert response["total_is_capped"] is False
    assert response["total_pages"] == (137 + 50 - 1) // 50

    for row in response["data"]:
        assert "total_count" not in row, "the window-function helper column must be stripped before serialising rows"


@pytest.mark.asyncio
async def test_spend_logs_ui_caps_total_for_large_result_sets(monkeypatch):
    """
    When more than the cap match, /spend/logs/ui reports the cap and flags
    `total_is_capped` so the UI can render `<cap>+` instead of an exact total
    that would require scanning the whole window (LIT-4119).
    """
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.spend_tracking.spend_management_endpoints import (
        SPEND_LOGS_PAGINATION_COUNT_CAP,
        ui_view_spend_logs,
    )

    page_rows = [{"request_id": "req-1", "metadata": "{}", "session_id": None}]
    mock_prisma = _make_ui_spend_logs_mock(count_total=SPEND_LOGS_PAGINATION_COUNT_CAP + 1, page_rows=page_rows)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma)

    auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin")
    mock_request = MagicMock()
    mock_request.url.path = "/spend/logs/ui"

    response = await ui_view_spend_logs(
        log_team_lookup=await get_log_team_lookup(),
        request=mock_request,
        api_key=None,
        user_id=None,
        request_id=None,
        search=None,
        start_date="2026-02-16 00:00:00",
        end_date="2026-02-16 23:59:59",
        page=1,
        page_size=50,
        sort_by="startTime",
        sort_order="desc",
        user_api_key_dict=auth,
    )

    assert response["total"] == SPEND_LOGS_PAGINATION_COUNT_CAP
    assert response["total_is_capped"] is True
    assert response["total_pages"] == (SPEND_LOGS_PAGINATION_COUNT_CAP + 50 - 1) // 50


@pytest.mark.asyncio
async def test_spend_logs_ui_empty_page_reports_zero_total(monkeypatch):
    """
    When nothing matches, the bounded count query returns a single row with a
    zero count (real `COUNT(*)` always returns one row) and the page query
    returns no rows, so the total is zero without an unbounded prisma `.count()`.
    """
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.spend_tracking.spend_management_endpoints import (
        ui_view_spend_logs,
    )

    # First query_raw call is the bounded count (0 matches), second is the empty
    # page.
    mock_prisma = MagicMock()
    mock_prisma.db = MagicMock()
    statement_timeout_reads(mock_prisma, AsyncMock(side_effect=[[{"total_count": 0}], []]))
    mock_prisma.db.litellm_spendlogs = MagicMock()
    mock_prisma.db.litellm_spendlogs.count = AsyncMock(return_value=0)

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma)

    auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin")
    mock_request = MagicMock()
    mock_request.url.path = "/spend/logs/ui"

    response = await ui_view_spend_logs(
        log_team_lookup=await get_log_team_lookup(),
        request=mock_request,
        api_key=None,
        user_id=None,
        request_id=None,
        search=None,
        start_date="2026-02-16 00:00:00",
        end_date="2026-02-16 23:59:59",
        page=1,
        page_size=50,
        sort_by="startTime",
        sort_order="desc",
        user_api_key_dict=auth,
    )

    mock_prisma.db.litellm_spendlogs.count.assert_not_called()
    assert response["total"] == 0
    assert response["total_pages"] == 0
    assert response["data"] == []


@pytest.mark.asyncio
async def test_spend_logs_ui_out_of_range_page_keeps_total(monkeypatch):
    """
    An out-of-range page (offset past the last matching row) returns no rows,
    but the bounded count query runs independently of the page query, so the
    total must not collapse to zero and no unbounded prisma `.count()` is
    needed. total/total_pages stay accurate off the hot path too.
    """
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.spend_tracking.spend_management_endpoints import (
        ui_view_spend_logs,
    )

    # First query_raw call is the bounded count (7 matches), second is the
    # out-of-range page (empty).
    mock_prisma = MagicMock()
    mock_prisma.db = MagicMock()
    statement_timeout_reads(mock_prisma, AsyncMock(side_effect=[[{"total_count": 7}], []]))
    mock_prisma.db.litellm_spendlogs = MagicMock()
    mock_prisma.db.litellm_spendlogs.count = AsyncMock(return_value=0)

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma)

    auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin")
    mock_request = MagicMock()
    mock_request.url.path = "/spend/logs/ui"

    response = await ui_view_spend_logs(
        log_team_lookup=await get_log_team_lookup(),
        request=mock_request,
        api_key=None,
        user_id=None,
        request_id=None,
        search=None,
        start_date="2026-02-16 00:00:00",
        end_date="2026-02-16 23:59:59",
        page=99,
        page_size=2,
        sort_by="startTime",
        sort_order="desc",
        user_api_key_dict=auth,
    )

    mock_prisma.db.litellm_spendlogs.count.assert_not_called()
    assert response["total"] == 7
    assert response["total_pages"] == (7 + 2 - 1) // 2
    assert response["data"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_id", "customer_id"),
    [(None, None), ("team_x", None), (None, "customer_x"), ("team_x", "customer_x")],
    ids=["no filter", "team", "customer", "team and customer"],
)
async def test_get_spend_by_team_leaves_an_unset_filter_out_of_the_query(
    team_id: str | None, customer_id: str | None
) -> None:
    """Postgres cannot drop a `$n IS NULL OR` filter from a reused plan, so repeated unfiltered reports slowed down"""
    mock_prisma: Final = MagicMock()
    mock_query_raw: Final = AsyncMock(return_value=[])
    statement_timeout_reads(mock_prisma, mock_query_raw)
    start_date: Final = datetime.datetime(2024, 1, 1, tzinfo=timezone.utc)
    end_date: Final = datetime.datetime(2024, 1, 31, tzinfo=timezone.utc)

    await get_spend_by_team(
        start_date=start_date, end_date=end_date, team_id=team_id, prisma_client=mock_prisma, customer_id=customer_id
    )

    sql, *params = mock_query_raw.call_args[0]
    where: Final = sql.split("WHERE")[1].split("GROUP BY")[0]
    assert ("sl.team_id" in where, "sl.end_user" in where) == (team_id is not None, customer_id is not None), where
    assert "IS NULL" not in where, where
    assert set(re.findall(r"\$(\d+)", sql)) == {str(index) for index in range(1, len(params) + 1)}, sql
    assert params == [start_date, end_date, *(value for value in (team_id, customer_id) if value is not None)]
    bound: Final = {
        column: params[int(index) - 1] for column, index in re.findall(r"(sl\.team_id|sl\.end_user) = \$(\d+)", where)
    }
    assert bound == {
        column: value for column, value in (("sl.team_id", team_id), ("sl.end_user", customer_id)) if value is not None
    }


@pytest.mark.asyncio
async def test_global_spend_report_team_group_forwards_team_id(monkeypatch):
    """
    GET /global/spend/report?group_by=team&team_id=X must filter to team X.

    Before LIT-4125 the group_by=team branch ran a query with no team_id
    predicate, so spend for every team in the range was returned regardless of
    team_id (team_id was only honored when a customer_id was also supplied).
    This asserts the endpoint forwards team_id into the DB query.
    """
    from litellm.proxy.spend_tracking.spend_management_endpoints import (
        get_global_spend_report,
    )

    mock_prisma = MagicMock()
    mock_prisma.db = MagicMock()
    statement_timeout_reads(mock_prisma, AsyncMock(return_value=[]))

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma)
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)

    await get_global_spend_report(
        start_date="2026-07-01",
        end_date="2026-07-03",
        group_by="team",
        api_key=None,
        internal_user_id=None,
        team_id="team_x",
        customer_id=None,
    )

    assert _spend_log_reads(mock_prisma).called, "query_raw should have been called"
    sql = _spend_log_reads(mock_prisma).call_args[0][0]
    params = _spend_log_reads(mock_prisma).call_args[0][1:]
    assert "team_x" in params, "team_id must be forwarded into the DB query params"
    assert "sl.team_id = $3" in sql, f"team query must filter on team_id. SQL was:\n{sql}"


@pytest.mark.asyncio
@pytest.mark.parametrize("group_by", ["team", "customer", "api_key"])
@pytest.mark.parametrize(
    ("team_id", "customer_id"), [(None, "customer_x"), ("team_x", None)], ids=["customer_id", "team_id"]
)
async def test_global_spend_report_filters_every_grouping_by_team_and_customer(
    monkeypatch: pytest.MonkeyPatch, group_by: str, team_id: str | None, customer_id: str | None
) -> None:
    from litellm.proxy.spend_tracking.spend_management_endpoints import get_global_spend_report

    mock_prisma: Final = MagicMock()
    statement_timeout_reads(mock_prisma, AsyncMock(return_value=[]))
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma)
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)

    await get_global_spend_report(
        start_date="2026-07-01",
        end_date="2026-07-03",
        group_by=group_by,
        api_key=None,
        internal_user_id=None,
        team_id=team_id,
        customer_id=customer_id,
    )

    sql, *params = _spend_log_reads(mock_prisma).call_args[0]
    assert params[2:] == [team_id or customer_id]
    assert ("sl.team_id = $3" in sql, "sl.end_user = $3" in sql) == (team_id is not None, customer_id is not None)
    assert "IS NULL OR" not in sql and "$4" not in sql


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scope", "group_by"),
    [({"api_key": "hash-1"}, "team"), ({"internal_user_id": "user-1"}, "team"), ({}, "customer"), ({}, "api_key")],
    ids=["key", "internal user", "customer grouping", "key grouping"],
)
@pytest.mark.parametrize(
    ("team_id", "customer_id", "expected"),
    [("team_x", None, ["team_x"]), ("", "customer_x", ["customer_x"]), (None, "", [])],
    ids=["team", "blank team", "blank customer"],
)
async def test_global_spend_report_narrows_every_scope_and_ignores_blank_filters(
    monkeypatch: pytest.MonkeyPatch,
    scope: dict[str, str],
    group_by: str,
    team_id: str | None,
    customer_id: str | None,
    expected: list[str | None],
) -> None:
    from litellm.proxy.spend_tracking.spend_management_endpoints import get_global_spend_report

    if not scope and team_id == "" and customer_id:
        pytest.skip("a team and a customer together use the combined report")
    mock_prisma: Final = MagicMock()
    statement_timeout_reads(mock_prisma, AsyncMock(return_value=[]))
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma)
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)

    await get_global_spend_report(
        start_date="2026-07-01",
        end_date="2026-07-03",
        group_by=group_by,
        api_key=scope.get("api_key"),
        internal_user_id=scope.get("internal_user_id"),
        team_id=team_id,
        customer_id=customer_id,
    )

    sql, *params = _spend_log_reads(mock_prisma).call_args[0]
    assert params[2 + len(scope) :] == expected
    assert ("sl.team_id = $" in sql, "sl.end_user = $" in sql) == (bool(team_id), bool(customer_id))
    assert f"${len(params)}" in sql and f"${len(params) + 1}" not in sql
    assert "IS NULL OR" not in sql


@pytest.mark.asyncio
async def test_spend_logs_ui_group_by_session_paginates_sessions(monkeypatch):
    """With group_by_session=true, /spend/logs/ui pages and counts sessions, not calls, one representative row per
    session, so the footer's total matches the rows shown (issue #38060)."""
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.spend_tracking.spend_management_endpoints import ui_view_spend_logs

    group_key = "COALESCE(NULLIF(session_id, ''), request_id), api_key"
    session_rows = [
        {"session_key": f"req-{index}", "api_key": "k", "last_activity": f"2026-02-16 10:{59 - index:02d}:00"}
        for index in range(51)
    ]
    representative_rows = [
        {"request_id": "req-1", "api_key": "k", "metadata": "{}", "session_id": None},
        {"request_id": "req-2", "api_key": "k", "metadata": "{}", "session_id": None},
    ]

    async def mock_query_raw(sql_query: str, *params: object) -> Sequence[Mapping[str, object]]:
        if "rows_read" in sql_query:
            return [{**row, "settled": True, "rows_read": 0, "session_count": 60} for row in session_rows]
        if "AS session_representatives" in sql_query:
            return representative_rows
        return []

    mock_prisma = MagicMock()
    mock_prisma.db = MagicMock()
    statement_timeout_reads(mock_prisma, AsyncMock(side_effect=mock_query_raw))
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma)

    auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin")
    mock_request = MagicMock()
    mock_request.url.path = "/spend/logs/ui"

    response = await ui_view_spend_logs(
        log_team_lookup=await get_log_team_lookup(),
        request=mock_request,
        api_key=None,
        user_id=None,
        request_id=None,
        search=None,
        start_date="2026-02-16 00:00:00",
        end_date="2026-02-16 23:59:59",
        page=1,
        page_size=50,
        sort_by="startTime",
        sort_order="desc",
        user_api_key_dict=auth,
        group_by_session=True,
        session_cursor=None,
        status_filter=None,
    )

    emitted = [call[0] for call in _spend_log_reads(mock_prisma).call_args_list]
    page_sql = emitted[0][0]
    assert "GROUP BY session_key, api_key" in page_sql, f"page must select sessions, not calls. SQL was:\n{page_sql}"
    assert "OFFSET" not in page_sql, "the startTime page must be keyset-selected, not offset-selected"
    assert "LIMIT 51 " in page_sql, "the page read fetches page_size + 1 sessions to detect has_more"

    rep_sql: Final = emitted[1][0]
    assert f"DISTINCT ON ({group_key})" in rep_sql, f"page must return one row per session. SQL was:\n{rep_sql}"
    assert (
        f"ORDER BY {group_key}, (call_type = 'asend_message') DESC, "
        "CASE WHEN call_type = 'asend_message' THEN \"endTime\" END DESC NULLS LAST, "
        "call_type IN ('call_mcp_tool', 'list_mcp_tools'), \"startTime\" DESC"
    ) in rep_sql, "the session representative must prefer the final agent outcome, then the newest non-MCP call"
    assert "COUNT(*) OVER ()" not in rep_sql

    assert [row["request_id"] for row in response["data"]] == ["req-1", "req-2"]
    assert response["total"] == 60
    assert response["total_is_capped"] is False
    assert response["total_pages"] == 2
    assert response["has_more"] is True
    assert response["next_session_cursor"] == "2026-02-16 10:10:00|k|req-49"


@pytest.mark.asyncio
async def test_spend_logs_ui_group_by_session_offset_pages_for_other_sorts(monkeypatch):
    """
    Sorting a grouped listing by a column other than startTime has no keyset
    to resume from, so it pages the DISTINCT ON representatives with OFFSET.
    """
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.spend_tracking.spend_management_endpoints import ui_view_spend_logs

    page_rows = [
        {"request_id": "req-1", "metadata": "{}", "session_id": None},
        {"request_id": "req-2", "metadata": "{}", "session_id": None},
    ]
    mock_prisma = _make_ui_spend_logs_mock(count_total=12, page_rows=page_rows)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma)

    auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin")
    mock_request = MagicMock()
    mock_request.url.path = "/spend/logs/ui"

    response = await ui_view_spend_logs(
        log_team_lookup=await get_log_team_lookup(),
        request=mock_request,
        api_key=None,
        user_id=None,
        request_id=None,
        search=None,
        start_date="2026-02-16 00:00:00",
        end_date="2026-02-16 23:59:59",
        page=2,
        page_size=50,
        sort_by="spend",
        sort_order="desc",
        user_api_key_dict=auth,
        group_by_session=True,
    )

    group_key = "COALESCE(NULLIF(session_id, ''), request_id), api_key"
    count_sql = _spend_log_reads(mock_prisma).call_args_list[0][0][0]
    assert f"GROUP BY {group_key}" in count_sql

    page_call = _spend_log_reads(mock_prisma).call_args_list[1][0]
    page_sql = page_call[0]
    assert f"DISTINCT ON ({group_key})" in page_sql
    assert "OFFSET" in page_sql
    assert page_call[-2:] == (50, 50), "page 2 of 50 skips the first 50 sessions"

    assert response["total"] == 12
    assert "next_session_cursor" not in response


@pytest.mark.asyncio
async def test_spend_logs_ui_request_id_lookup_with_grouping_returns_exact_row(monkeypatch):
    """
    A request_id lookup with group_by_session=true must still resolve the
    exact requested row: the filter runs before grouping, so the row is its
    own group's representative and deep links keep working.
    """
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.spend_tracking.spend_management_endpoints import ui_view_spend_logs

    target_row = {"request_id": "req-deep-link", "metadata": "{}", "session_id": None}
    mock_prisma = _make_ui_spend_logs_mock(count_total=1, page_rows=[target_row])
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma)

    auth = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin")
    mock_request = MagicMock()
    mock_request.url.path = "/spend/logs/ui"

    response = await ui_view_spend_logs(
        log_team_lookup=await get_log_team_lookup(),
        request=mock_request,
        api_key=None,
        user_id=None,
        request_id="req-deep-link",
        search=None,
        start_date=None,
        end_date=None,
        page=1,
        page_size=1,
        sort_by="startTime",
        sort_order="desc",
        user_api_key_dict=auth,
        group_by_session=True,
    )

    page_call = _spend_log_reads(mock_prisma).call_args_list[1]
    assert "request_id = $" in page_call[0][0], "the request_id equality filter must survive grouping"
    assert "req-deep-link" in page_call[0]
    assert [row["request_id"] for row in response["data"]] == ["req-deep-link"]
    assert response["total"] == 1


async def _spend_logs_ui_page(mock_prisma: MagicMock, monkeypatch: pytest.MonkeyPatch) -> Mapping[str, object]:
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.spend_tracking.spend_management_endpoints import ui_view_spend_logs

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma)
    mock_request = MagicMock()
    mock_request.url.path = "/spend/logs/ui"
    return await ui_view_spend_logs(
        log_team_lookup=await get_log_team_lookup(),
        request=mock_request,
        api_key=None,
        user_id=None,
        request_id=None,
        search=None,
        start_date="2026-02-16 00:00:00",
        end_date="2026-02-16 23:59:59",
        page=1,
        page_size=50,
        sort_by="startTime",
        sort_order="desc",
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin"),
    )


@pytest.mark.asyncio
async def test_spend_logs_ui_reads_are_cancelled_by_postgres_after_30s(monkeypatch: pytest.MonkeyPatch):
    """Prisma's HTTP client gives up at 30s either way; without SET LOCAL statement_timeout the scan kept running."""
    mock_prisma = MagicMock()
    transaction = statement_timeout_reads(mock_prisma, AsyncMock(side_effect=[[{"total_count": 0}], []]))

    await _spend_logs_ui_page(mock_prisma, monkeypatch)

    assert transaction.statements == ("SET LOCAL statement_timeout = 30000",) * 2
    assert mock_prisma.read_db.tx.call_args.kwargs["timeout"] > datetime.timedelta(seconds=30)


@pytest.mark.asyncio
async def test_spend_logs_ui_cancelled_read_is_reported_as_503_with_a_date_range_hint(monkeypatch: pytest.MonkeyPatch):
    from litellm.proxy._types import ProxyException

    mock_prisma = MagicMock()
    statement_timeout_reads(mock_prisma, AsyncMock(side_effect=statement_timeout_error()))

    with pytest.raises(ProxyException) as exc_info:
        await _spend_logs_ui_page(mock_prisma, monkeypatch)

    assert str(exc_info.value.code) == "503"
    assert "Spend logs took longer than 30s. Pick a shorter date range" in exc_info.value.message


@pytest.mark.asyncio
async def test_global_spend_report_returns_the_503_hint_not_its_catch_all_400_when_postgres_cancels(
    monkeypatch: pytest.MonkeyPatch,
):
    from fastapi import HTTPException

    from litellm.proxy.spend_tracking.spend_management_endpoints import get_global_spend_report

    mock_prisma = MagicMock()
    statement_timeout_reads(mock_prisma, AsyncMock(side_effect=statement_timeout_error()))
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma)

    with pytest.raises(HTTPException) as exc_info:
        await get_global_spend_report(
            start_date="2026-02-01",
            end_date="2026-02-16",
            group_by="api_key",
            api_key=None,
            internal_user_id=None,
            team_id=None,
            customer_id=None,
        )

    assert exc_info.value.status_code == 503
    assert "Spend logs took longer than 30s. Pick a shorter date range" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_global_spend_report_reads_are_cancelled_by_postgres_after_30s(monkeypatch: pytest.MonkeyPatch):
    from litellm.proxy.spend_tracking.spend_management_endpoints import get_global_spend_report

    mock_prisma = MagicMock()
    transaction = statement_timeout_reads(mock_prisma, AsyncMock(return_value=[]))
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma)

    await get_global_spend_report(
        start_date="2026-02-01",
        end_date="2026-02-16",
        group_by="api_key",
        api_key=None,
        internal_user_id=None,
        team_id=None,
        customer_id=None,
    )

    assert transaction.statements == ("SET LOCAL statement_timeout = 30000",)
