from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock

import pytest

from litellm.proxy import proxy_server
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.management_endpoints.user_agent_analytics_endpoints import (
    ActiveUsersAnalyticsResponse,
    DistinctTagResponse,
    DistinctTagsResponse,
    PerUserMetrics,
    TagActiveUsersResponse,
    get_daily_active_users,
    get_distinct_user_agent_tags,
    get_per_user_analytics,
)


def _prisma_returning(rows: list[dict[str, object]]) -> SimpleNamespace:
    return SimpleNamespace(db=SimpleNamespace(query_raw=AsyncMock(return_value=rows)))


@pytest.mark.asyncio
async def test_distinct_user_agent_tags_are_read_from_the_raw_query_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_returning([{"tag": "User-Agent:curl", "usage_count": 7}, {"tag": "prod", "usage_count": 2}])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    response: Final = await get_distinct_user_agent_tags(user_api_key_dict=UserAPIKeyAuth())

    assert response == DistinctTagsResponse(
        results=[DistinctTagResponse(tag="User-Agent:curl"), DistinctTagResponse(tag="prod")]
    )
    assert len(prisma.db.query_raw.await_args.args) == 1


@pytest.mark.asyncio
async def test_daily_active_users_forwards_each_tag_filter_as_a_query_parameter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prisma: Final = _prisma_returning([{"tag": "User-Agent:curl", "active_users": 3, "date": "2026-08-01"}])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    response: Final = await get_daily_active_users(
        tag_filter=None,
        tag_filters=["User-Agent:curl", "prod"],
        user_api_key_dict=UserAPIKeyAuth(),
    )

    assert response == ActiveUsersAnalyticsResponse(
        results=[TagActiveUsersResponse(tag="User-Agent:curl", active_users=3, date="2026-08-01")]
    )
    sql_query, *params = prisma.db.query_raw.await_args.args
    assert params[2:] == ["User-Agent:curl", "prod"]
    assert "dts.tag = $3 OR dts.tag = $4" in sql_query


def _patch_prisma(monkeypatch: pytest.MonkeyPatch, rows: list[dict[str, object]]) -> AsyncMock:
    query_raw: Final = AsyncMock(return_value=rows)
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(db=SimpleNamespace(query_raw=query_raw)))
    return query_raw


def _sent_query(query_raw: AsyncMock) -> tuple[str, list[str]]:
    call: Final = query_raw.await_args
    assert call is not None
    args: Final[tuple[object, ...]] = call.args
    sql_query: Final = args[0]
    assert isinstance(sql_query, str)
    return sql_query, [str(param) for param in args[1:]]


def _per_user_row(user_id: str, successful_requests: int, spend: str) -> dict[str, object]:
    return {
        "user_id": user_id,
        "user_email": f"{user_id}@example.com",
        "user_agent": "User-Agent: opencode",
        "successful_requests": successful_requests,
        "failed_requests": 1,
        "total_requests": successful_requests + 1,
        "total_tokens": "1500",
        "spend": spend,
    }


@pytest.mark.asyncio
async def test_per_user_analytics_without_tag_filter_counts_each_request_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    query_raw: Final = _patch_prisma(monkeypatch, [_per_user_row("alice", 10, "2.5")])

    response: Final = await get_per_user_analytics(
        tag_filter=None, tag_filters=None, page=1, page_size=50, user_api_key_dict=UserAPIKeyAuth()
    )

    assert response.results == [
        PerUserMetrics(
            user_id="alice",
            user_email="alice@example.com",
            user_agent="User-Agent: opencode",
            successful_requests=10,
            failed_requests=1,
            total_requests=11,
            total_tokens=1500,
            spend=2.5,
        )
    ]
    sql_query, params = _sent_query(query_raw)
    assert len(params) == 2
    user_totals_sql: Final = sql_query.split("top_agent AS")[0]
    assert 'FROM "LiteLLM_DailyUserSpend" dus' in user_totals_sql
    assert "LiteLLM_DailyTagSpend" not in user_totals_sql


@pytest.mark.asyncio
async def test_per_user_analytics_sums_only_the_selected_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    query_raw: Final = _patch_prisma(monkeypatch, [_per_user_row("alice", 10, "2.5")])

    await get_per_user_analytics(
        tag_filter=None,
        tag_filters=["User-Agent: opencode", "User-Agent: curl"],
        page=1,
        page_size=50,
        user_api_key_dict=UserAPIKeyAuth(),
    )

    sql_query, params = _sent_query(query_raw)
    assert params[2:] == ["User-Agent: opencode", "User-Agent: curl"]
    user_totals_sql: Final = sql_query.split("top_agent AS")[0]
    assert 'FROM "LiteLLM_DailyTagSpend" dts' in user_totals_sql
    assert "(dts.tag = $3 OR dts.tag = $4)" in user_totals_sql
    assert "LiteLLM_DailyUserSpend" not in sql_query


@pytest.mark.asyncio
async def test_per_user_analytics_legacy_tag_filter_is_a_bound_substring_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    query_raw: Final = _patch_prisma(monkeypatch, [])

    await get_per_user_analytics(
        tag_filter="50%_off", tag_filters=None, page=1, page_size=50, user_api_key_dict=UserAPIKeyAuth()
    )

    sql_query, params = _sent_query(query_raw)
    assert params[2:] == ["50%_off"]
    assert "strpos(dts.tag, $3) > 0" in sql_query


@pytest.mark.asyncio
async def test_per_user_analytics_pages_users_by_successful_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    _ = _patch_prisma(
        monkeypatch,
        [_per_user_row("bob", 3, "0.1"), _per_user_row("alice", 10, "2.5"), _per_user_row("carol", 7, "1")],
    )

    response: Final = await get_per_user_analytics(
        tag_filter=None, tag_filters=None, page=2, page_size=2, user_api_key_dict=UserAPIKeyAuth()
    )

    assert [m.user_id for m in response.results] == ["bob"]
    assert (response.total_count, response.total_pages) == (3, 2)
