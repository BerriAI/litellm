from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock

import pytest

from litellm import constants
from litellm.proxy import proxy_server
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.management_endpoints.user_agent_analytics_endpoints import (
    ActiveUsersAnalyticsResponse,
    DistinctTagResponse,
    DistinctTagsResponse,
    PerUserAnalyticsResponse,
    PerUserMetrics,
    TagActiveUsersResponse,
    get_daily_active_users,
    get_distinct_user_agent_tags,
    get_per_user_analytics,
    get_tag_summary,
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


@pytest.mark.asyncio
async def test_per_user_analytics_pages_users_in_sql_and_binds_tag_filters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prisma: Final = _prisma_returning(
        [
            {
                "total_count": 2,
                "user_id": "alice",
                "user_email": "alice@example.com",
                "user_agent": "User-Agent: opencode",
                "successful_requests": 6,
                "failed_requests": 1,
                "total_requests": 7,
                "total_tokens": "180",
                "spend": "0.3",
            }
        ]
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    response: Final = await get_per_user_analytics(
        tag_filter=None,
        tag_filters=["User-Agent: opencode", "User-Agent: curl"],
        page=1,
        page_size=1,
        user_api_key_dict=UserAPIKeyAuth(),
    )

    assert response == PerUserAnalyticsResponse(
        results=[
            PerUserMetrics(
                user_id="alice",
                user_email="alice@example.com",
                user_agent="User-Agent: opencode",
                successful_requests=6,
                failed_requests=1,
                total_requests=7,
                total_tokens=180,
                spend=0.3,
            )
        ],
        total_count=2,
        page=1,
        page_size=1,
        total_pages=2,
    )
    sql_query, *params = prisma.db.query_raw.await_args.args
    assert "ORDER BY successful_requests DESC, user_id ASC" in sql_query
    assert "LIMIT $5 OFFSET $6" in sql_query
    assert "vt.user_id IN (SELECT user_id FROM paged_users WHERE user_id IS NOT NULL)" in sql_query
    assert params[2:] == ["User-Agent: opencode", "User-Agent: curl", 1, 0]


@pytest.mark.asyncio
async def test_per_user_analytics_keeps_total_count_on_out_of_range_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prisma: Final = _prisma_returning([{"total_count": 3, "user_id": None}])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    response: Final = await get_per_user_analytics(
        tag_filter=None,
        tag_filters=None,
        page=4,
        page_size=1,
        user_api_key_dict=UserAPIKeyAuth(),
    )

    assert response == PerUserAnalyticsResponse(
        results=[],
        total_count=3,
        page=4,
        page_size=1,
        total_pages=3,
    )
    sql_query, *params = prisma.db.query_raw.await_args.args
    assert "WHERE EXISTS (" in sql_query
    assert "ORDER BY successful_requests DESC, user_id ASC" in sql_query
    assert "LIMIT $3 OFFSET $4" in sql_query
    assert params[2:] == [1, 3]


@pytest.mark.asyncio
async def test_tag_summary_caps_the_tags_read_from_the_database_by_default_and_when_passed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prisma: Final = _prisma_returning([{"tag": "prod", "unique_users": 2, "total_requests": 9}])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    default_response: Final = await get_tag_summary(
        start_date="2026-08-01",
        end_date="2026-08-31",
        tag_filter=None,
        tag_filters=None,
        user_api_key_dict=UserAPIKeyAuth(),
    )

    assert [row.tag for row in default_response.results] == ["prod"]
    default_sql, *default_params = prisma.db.query_raw.await_args.args
    assert default_params == ["2026-08-01", "2026-08-31", constants.USAGE_TOP_TAGS_DEFAULT]
    assert "LIMIT $3" in default_sql
    assert "ORDER BY (dts.tag LIKE 'User-Agent:%') DESC, total_requests DESC, dts.tag" in default_sql

    explicit_response: Final = await get_tag_summary(
        start_date="2026-08-01",
        end_date="2026-08-31",
        tag_filter=None,
        tag_filters=["prod", "dev"],
        limit=25,
        user_api_key_dict=UserAPIKeyAuth(),
    )

    assert [row.tag for row in explicit_response.results] == ["prod"]
    sql_query, *params = prisma.db.query_raw.await_args.args
    assert params == ["2026-08-01", "2026-08-31", "prod", "dev", 25]
    assert "LIMIT $5" in sql_query
    assert "ORDER BY (dts.tag LIKE 'User-Agent:%') DESC, total_requests DESC, dts.tag" in sql_query
