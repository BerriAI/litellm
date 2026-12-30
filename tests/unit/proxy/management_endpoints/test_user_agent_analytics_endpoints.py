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
async def test_per_user_analytics_pages_users_by_successful_requests_and_binds_tag_filters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prisma: Final = _prisma_returning(
        [
            {
                "user_id": "bob",
                "user_email": None,
                "user_agent": None,
                "successful_requests": 4,
                "failed_requests": 0,
                "total_requests": 4,
                "total_tokens": "120",
                "spend": "0.2",
            },
            {
                "user_id": "alice",
                "user_email": "alice@example.com",
                "user_agent": "User-Agent: opencode",
                "successful_requests": 6,
                "failed_requests": 1,
                "total_requests": 7,
                "total_tokens": "180",
                "spend": "0.3",
            },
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
    assert prisma.db.query_raw.await_args.args[3:] == ("User-Agent: opencode", "User-Agent: curl")


@pytest.mark.asyncio
@pytest.mark.parametrize("database_order", [("bob", "alice", "carol"), ("carol", "bob", "alice")])
async def test_per_user_analytics_pages_tied_users_in_user_id_order(
    monkeypatch: pytest.MonkeyPatch,
    database_order: tuple[str, ...],
) -> None:
    prisma: Final = _prisma_returning([{"user_id": user_id, "successful_requests": 4} for user_id in database_order])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    pages: Final = [
        await get_per_user_analytics(
            tag_filter=None,
            tag_filters=None,
            page=page,
            page_size=1,
            user_api_key_dict=UserAPIKeyAuth(),
        )
        for page in (1, 2, 3)
    ]

    assert [[row.user_id for row in page.results] for page in pages] == [["alice"], ["bob"], ["carol"]]


@pytest.mark.asyncio
async def test_tag_summary_caps_the_tags_read_from_the_database(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_returning([{"tag": "prod", "unique_users": 2, "total_requests": 9}])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    response: Final = await get_tag_summary(
        start_date="2026-08-01",
        end_date="2026-08-31",
        tag_filter=None,
        tag_filters=["prod", "dev"],
        limit=25,
        user_api_key_dict=UserAPIKeyAuth(),
    )

    assert [row.tag for row in response.results] == ["prod"]
    sql_query, *params = prisma.db.query_raw.await_args.args
    assert params == ["2026-08-01", "2026-08-31", "prod", "dev", 25]
    assert "LIMIT $5" in sql_query
    assert "ORDER BY (dts.tag LIKE 'User-Agent:%') DESC, total_requests DESC, dts.tag" in sql_query
