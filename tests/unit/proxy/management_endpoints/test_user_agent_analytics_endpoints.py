from datetime import date
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.management_endpoints.user_agent_analytics_endpoints import (
    ActiveUsersAnalyticsResponse,
    ClientUsageMetrics,
    ClientUsageResponse,
    DistinctTagResponse,
    DistinctTagsResponse,
    TagActiveUsersResponse,
    get_client_usage,
    get_daily_active_users,
    get_distinct_user_agent_tags,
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
async def test_client_usage_binds_the_date_range_and_subscription_call_type(monkeypatch: pytest.MonkeyPatch) -> None:
    row = ClientUsageMetrics(
        product="antigravity",
        subscription=True,
        authenticated_with_virtual_key=True,
        requests=2,
        tokens=500,
        spend=None,
    )
    prisma: Final = _prisma_returning([row.model_dump()])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    response = await get_client_usage(
        date(2026, 12, 3), date(2026, 12, 4), UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY)
    )

    assert response == ClientUsageResponse(results=[row])
    sql, *params = prisma.db.query_raw.await_args.args
    assert params == ["2026-12-03", "2026-12-04", "antigravity_subscription_list_price_estimate"]
    assert 'FROM "LiteLLM_SpendLogs"' in sql
    assert sql.index("metadata->>'user_agent'") < sql.index("request_tags,")
    assert '@ starts with "User-Agent: "' in sql


@pytest.mark.asyncio
async def test_client_usage_denies_non_proxy_admins_before_querying(monkeypatch: pytest.MonkeyPatch) -> None:
    prisma: Final = _prisma_returning([])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    with pytest.raises(HTTPException) as exc:
        await get_client_usage(date(2026, 12, 3), date(2026, 12, 4), UserAPIKeyAuth())

    assert exc.value.status_code == 403
    prisma.db.query_raw.assert_not_awaited()
