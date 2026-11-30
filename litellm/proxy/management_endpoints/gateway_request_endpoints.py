"""
GATEWAY REQUEST COUNTS (SGR)

GET /gateway/daily/activity - successful/failed gateway requests by date and route

Source of truth is LiteLLM_DailyGatewayRequests, written at the ASGI edge by
BillableRequestMetricsMiddleware. This counts what the proxy answered, so it is
independent of whether a request reached litellm's logging callbacks.

The table carries no key/user/team dimension, so these totals are deployment-wide
and the endpoint is restricted to proxy admin roles.
"""

from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from typing import Annotated, Final

from fastapi import APIRouter, Depends, HTTPException, Query

from litellm._logging import verbose_proxy_logger
from litellm.models.gateway_activity import GatewayRouteActivity, GatewayStatusCodeActivity
from litellm.proxy._types import CommonProxyErrors, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.deps.repositories import GatewayActivityRepositoryDep
from litellm.types.proxy.gateway_requests import (
    GatewayRequestActivityResponse,
    GatewayRequestBreakdownEntry,
    GatewayRequestDailyEntry,
    GatewayRequestStatusCodeEntry,
)

router: Final = APIRouter()

_DEFAULT_LOOKBACK_DAYS: Final = 30


def _default_range() -> tuple[str, str]:
    end: Final = datetime.now(timezone.utc)
    start: Final = end - timedelta(days=_DEFAULT_LOOKBACK_DAYS)
    return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")


def _fold_by_date(rows: Sequence[GatewayRouteActivity]) -> tuple[GatewayRequestDailyEntry, ...]:
    dates: Final = sorted(frozenset(row.date for row in rows))
    return tuple(
        GatewayRequestDailyEntry(
            date=date,
            successful_requests=sum(row.successful_requests for row in rows if row.date == date),
            failed_requests=sum(row.failed_requests for row in rows if row.date == date),
        )
        for date in dates
    )


def _fold_by_route(rows: Sequence[GatewayRouteActivity]) -> tuple[GatewayRequestBreakdownEntry, ...]:
    pairs: Final = sorted(frozenset((row.category, row.route) for row in rows))
    entries: Final = tuple(
        GatewayRequestBreakdownEntry(
            category=category,
            route=route,
            successful_requests=sum(
                row.successful_requests for row in rows if row.category == category and row.route == route
            ),
            failed_requests=sum(row.failed_requests for row in rows if row.category == category and row.route == route),
        )
        for category, route in pairs
    )
    return tuple(sorted(entries, key=lambda entry: entry.successful_requests, reverse=True))


def _fold_by_status_code(
    rows: Sequence[GatewayStatusCodeActivity],
) -> tuple[GatewayRequestStatusCodeEntry, ...]:
    return tuple(
        GatewayRequestStatusCodeEntry(status_code=row.status_code, failed_requests=row.failed_requests)
        for row in sorted(rows, key=lambda row: (-row.failed_requests, row.status_code))
    )


@router.get(
    "/gateway/daily/activity",
    tags=["Budget & Spend Tracking"],
    response_model=GatewayRequestActivityResponse,
)
async def get_gateway_daily_activity(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    activity: GatewayActivityRepositoryDep,
    start_date: str | None = Query(default=None, description="Start date in YYYY-MM-DD format"),
    end_date: str | None = Query(default=None, description="End date in YYYY-MM-DD format"),
    include_prior_activity: Annotated[
        bool, Query(description="Check for recorded requests before the start date")
    ] = False,
) -> GatewayRequestActivityResponse:
    """
    Successful and failed gateway requests, counted at the ASGI edge.

    Deployment-wide: the underlying table has no per-key or per-user dimension,
    so this is admin-only.
    """
    if user_api_key_dict.user_role not in (
        LitellmUserRoles.PROXY_ADMIN,
        LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
    ):
        raise HTTPException(
            status_code=403,
            detail="Only proxy admin roles can view gateway request counts across the deployment",
        )

    if activity is None:
        raise HTTPException(status_code=500, detail=CommonProxyErrors.db_not_connected_error.value)

    default_start, default_end = _default_range()
    selected_start: Final = start_date or default_start
    selected_end: Final = end_date or default_end
    activity_rows: Final = await activity.get_activity(selected_start, selected_end)
    has_prior_activity: Final = await activity.has_activity_before(selected_start) if include_prior_activity else None
    rows: Final = tuple(row for row in activity_rows if isinstance(row, GatewayRouteActivity))
    status_code_rows: Final = tuple(row for row in activity_rows if isinstance(row, GatewayStatusCodeActivity))
    verbose_proxy_logger.debug("/gateway/daily/activity - aggregated %d rows", len(rows))

    return GatewayRequestActivityResponse(
        total_successful_requests=sum(row.successful_requests for row in rows),
        total_failed_requests=sum(row.failed_requests for row in rows),
        by_date=_fold_by_date(rows),
        by_route=_fold_by_route(rows),
        by_status_code=_fold_by_status_code(status_code_rows),
        has_prior_activity=has_prior_activity,
    )
