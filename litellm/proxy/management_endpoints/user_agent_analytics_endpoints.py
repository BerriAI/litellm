"""
User Agent Analytics Endpoints

This module provides optimized endpoints for tracking user agent activity metrics including:
- Daily Active Users (DAU) by tags for configurable number of days
- Weekly Active Users (WAU) by tags for configurable number of weeks
- Monthly Active Users (MAU) by tags for configurable number of months
- Summary analytics by tags

These endpoints use optimized single SQL queries with joins to efficiently calculate
user metrics from tag activity data and return time series for dashboard visualization.
"""

from datetime import datetime, timedelta
from typing import Final

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import ConfigDict, TypeAdapter

from litellm.proxy._types import CommonProxyErrors, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.repositories import rows as database_rows
from litellm.types.llms.base import LiteLLMBaseModel

# Constants for analytics periods
MAX_DAYS: Final = 7  # Number of days to show in DAU analytics
MAX_WEEKS: Final = 7  # Number of weeks to show in WAU analytics
MAX_MONTHS: Final = 7  # Number of months to show in MAU analytics
MAX_TAGS: Final = 250  # Maximum number of distinct tags to return

router: Final = APIRouter()


class TagActiveUsersResponse(LiteLLMBaseModel):
    """Response for tag active users metrics"""

    tag: str
    active_users: int
    date: str  # The specific date or period identifier
    period_start: str | None = None  # For WAU/MAU, this will be the start of the period
    period_end: str | None = None  # For WAU/MAU, this will be the end of the period


class ActiveUsersAnalyticsResponse(LiteLLMBaseModel):
    """Response for active users analytics"""

    results: list[TagActiveUsersResponse]


class TagSummaryMetrics(LiteLLMBaseModel):
    """Summary metrics for a tag"""

    tag: str
    unique_users: int
    total_requests: int
    successful_requests: int
    failed_requests: int
    total_tokens: int
    total_spend: float


class TagSummaryResponse(LiteLLMBaseModel):
    """Response for tag summary analytics"""

    results: list[TagSummaryMetrics]


class DistinctTagResponse(LiteLLMBaseModel):
    """Response for distinct user agent tags"""

    tag: str


class DistinctTagsResponse(LiteLLMBaseModel):
    """Response for all distinct user agent tags"""

    results: list[DistinctTagResponse]


class PerUserMetrics(LiteLLMBaseModel):
    """Metrics for individual user"""

    user_id: str
    user_email: str | None = None
    user_agent: str | None = None
    successful_requests: int = 0
    failed_requests: int = 0
    total_requests: int = 0
    total_tokens: int = 0
    spend: float = 0.0


class PerUserAnalyticsResponse(LiteLLMBaseModel):
    """Response for per-user analytics"""

    results: list[PerUserMetrics]
    total_count: int
    page: int
    page_size: int
    total_pages: int


class _DistinctTagRow(LiteLLMBaseModel):
    tag: str


class _ActiveUsersRow(LiteLLMBaseModel):
    tag: str
    active_users: int
    date: str
    period_start: str | None = None
    period_end: str | None = None


class _TagSummaryRow(LiteLLMBaseModel):
    tag: str
    unique_users: int | None = None
    total_requests: float | int | str | None = None
    successful_requests: float | int | str | None = None
    failed_requests: float | int | str | None = None
    total_tokens: float | int | str | None = None
    total_spend: float | int | str | None = None


class _PerUserRow(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str
    user_email: str | None = None
    user_agent: str | None = None
    successful_requests: float | int | str | None = None
    failed_requests: float | int | str | None = None
    total_requests: float | int | str | None = None
    total_tokens: float | int | str | None = None
    spend: float | int | str | None = None


_DISTINCT_TAG_ROWS: Final = TypeAdapter(list[_DistinctTagRow])
_ACTIVE_USERS_ROWS: Final = TypeAdapter(list[_ActiveUsersRow])
_TAG_SUMMARY_ROWS: Final = TypeAdapter(list[_TagSummaryRow])
_PER_USER_ROWS: Final = TypeAdapter(list[_PerUserRow])


@router.get(
    "/tag/distinct",
    response_model=DistinctTagsResponse,
    tags=["tag management", "user agent analytics"],
    dependencies=[Depends(user_api_key_auth)],
)
async def get_distinct_user_agent_tags(
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Get all distinct user agent tags up to a maximum of {MAX_TAGS} tags.

    This endpoint returns all unique user agent tags found in the database,
    sorted by frequency of usage.

    Returns:
        DistinctTagsResponse: List of distinct user agent tags
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    try:
        db_response: Final = _DISTINCT_TAG_ROWS.validate_python(
            await database_rows.DailyTagSpendRowsRepository(prisma_client).distinct_user_agent_tags(MAX_TAGS)
        )

        results: Final = [DistinctTagResponse(tag=row.tag) for row in db_response]

        return DistinctTagsResponse(results=results)

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch distinct user agent tags: {e}",
        )


@router.get(
    "/tag/dau",
    response_model=ActiveUsersAnalyticsResponse,
    tags=["tag management", "user agent analytics"],
    dependencies=[Depends(user_api_key_auth)],
)
async def get_daily_active_users(
    tag_filter: str | None = Query(
        default=None,
        description="Filter by specific tag (optional)",
    ),
    tag_filters: list[str] | None = Query(
        default=None,
        description="Filter by multiple specific tags (optional, takes precedence over tag_filter)",
    ),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Get Daily Active Users (DAU) by tags for the last {MAX_DAYS} days ending on UTC today + 1 day.

    This endpoint efficiently calculates unique users per tag for each of the last {MAX_DAYS} days
    using a single optimized SQL query, perfect for dashboard time series visualization.

    Args:
        tag_filter: Optional filter to specific tag (legacy)
        tag_filters: Optional filter to multiple specific tags (takes precedence over tag_filter)

    Returns:
        ActiveUsersAnalyticsResponse: DAU data by tag for each of the last {MAX_DAYS} days
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    try:
        # Calculate end_date as UTC today + 1 day
        from datetime import timezone

        end_dt = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
        end_date: Final = end_dt.strftime("%Y-%m-%d")

        # Calculate date range (last MAX_DAYS days)
        start_dt: Final = end_dt - timedelta(days=MAX_DAYS)
        start_date: Final = start_dt.strftime("%Y-%m-%d")

        db_response: Final = _ACTIVE_USERS_ROWS.validate_python(
            await database_rows.DailyTagSpendRowsRepository(prisma_client).daily_active_users(
                start_date, end_date, tag_filters or (), tag_filter or None
            )
        )

        results: Final = [
            TagActiveUsersResponse(tag=row.tag, active_users=row.active_users, date=row.date) for row in db_response
        ]

        return ActiveUsersAnalyticsResponse(results=results)

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch DAU analytics: {e}",
        )


@router.get(
    "/tag/wau",
    response_model=ActiveUsersAnalyticsResponse,
    tags=["tag management", "user agent analytics"],
    dependencies=[Depends(user_api_key_auth)],
)
async def get_weekly_active_users(
    tag_filter: str | None = Query(
        default=None,
        description="Filter by specific tag (optional)",
    ),
    tag_filters: list[str] | None = Query(
        default=None,
        description="Filter by multiple specific tags (optional, takes precedence over tag_filter)",
    ),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Get Weekly Active Users (WAU) by tags for the last {MAX_WEEKS} weeks ending on UTC today + 1 day.

    Shows week-by-week breakdown:
    - Week 1 (Jan 1): Earliest week (7 weeks ago)
    - Week 2 (Jan 8): Next week (6 weeks ago)
    - Week 3 (Jan 15): Next week (5 weeks ago)
    - ... and so on for {MAX_WEEKS} weeks total
    - Week 7: Most recent week ending on UTC today + 1 day

    Args:
        tag_filter: Optional filter to specific tag (legacy)
        tag_filters: Optional filter to multiple specific tags (takes precedence over tag_filter)

    Returns:
        ActiveUsersAnalyticsResponse: WAU data by tag for each of the last {MAX_WEEKS} weeks with descriptive week labels (e.g., "Week 1 (Jan 1)")
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    try:
        # Calculate end_date as UTC today + 1 day
        from datetime import timezone

        end_dt = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
        end_date: Final = end_dt.strftime("%Y-%m-%d")

        # Calculate date range for all weeks (49 days total)
        # Start from 48 days before end_date to cover exactly MAX_WEEKS complete weeks
        start_dt: Final = end_dt - timedelta(days=(MAX_WEEKS * 7 - 1))  # MAX_WEEKS weeks * 7 days - 1
        start_date: Final = start_dt.strftime("%Y-%m-%d")

        db_response: Final = _ACTIVE_USERS_ROWS.validate_python(
            await database_rows.DailyTagSpendRowsRepository(prisma_client).weekly_active_users(
                start_date, end_date, tag_filters or (), tag_filter or None, MAX_WEEKS
            )
        )

        results: Final = [
            TagActiveUsersResponse(
                tag=row.tag,
                active_users=row.active_users,
                date=row.date,  # This will be "Week 1 (Jan 15)", "Week 2 (Jan 8)", etc.
                period_start=row.period_start,
                period_end=row.period_end,
            )
            for row in db_response
        ]

        return ActiveUsersAnalyticsResponse(results=results)

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch WAU analytics: {e}",
        )


@router.get(
    "/tag/mau",
    response_model=ActiveUsersAnalyticsResponse,
    tags=["tag management", "user agent analytics"],
    dependencies=[Depends(user_api_key_auth)],
)
async def get_monthly_active_users(
    tag_filter: str | None = Query(
        default=None,
        description="Filter by specific tag (optional)",
    ),
    tag_filters: list[str] | None = Query(
        default=None,
        description="Filter by multiple specific tags (optional, takes precedence over tag_filter)",
    ),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Get Monthly Active Users (MAU) by tags for the last {MAX_MONTHS} months ending on UTC today + 1 day.

    Shows month-by-month breakdown:
    - Month 1 (Nov): Earliest month (7 months ago, 30-day period)
    - Month 2 (Dec): Next month (6 months ago)
    - Month 3 (Jan): Next month (5 months ago)
    - ... and so on for {MAX_MONTHS} months total
    - Month 7: Most recent month ending on UTC today + 1 day

    Args:
        tag_filter: Optional filter to specific tag (legacy)
        tag_filters: Optional filter to multiple specific tags (takes precedence over tag_filter)

    Returns:
        ActiveUsersAnalyticsResponse: MAU data by tag for each of the last {MAX_MONTHS} months with descriptive month labels (e.g., "Month 1 (Nov)")
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    try:
        # Calculate end_date as UTC today + 1 day
        from datetime import timezone

        end_dt = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
        end_date: Final = end_dt.strftime("%Y-%m-%d")

        # Calculate date range for all months (210 days total)
        # Start from 209 days before end_date to cover exactly MAX_MONTHS complete months
        start_dt: Final = end_dt - timedelta(days=(MAX_MONTHS * 30 - 1))  # MAX_MONTHS months * 30 days - 1
        start_date: Final = start_dt.strftime("%Y-%m-%d")

        db_response: Final = _ACTIVE_USERS_ROWS.validate_python(
            await database_rows.DailyTagSpendRowsRepository(prisma_client).monthly_active_users(
                start_date, end_date, tag_filters or (), tag_filter or None, MAX_MONTHS
            )
        )

        results: Final = [
            TagActiveUsersResponse(
                tag=row.tag,
                active_users=row.active_users,
                date=row.date,  # This will be "Month 1 (Jan)", "Month 2 (Dec)", etc.
                period_start=row.period_start,
                period_end=row.period_end,
            )
            for row in db_response
        ]

        return ActiveUsersAnalyticsResponse(results=results)

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch MAU analytics: {e}",
        )


@router.get(
    "/tag/summary",
    response_model=TagSummaryResponse,
    tags=["tag management", "user agent analytics"],
    dependencies=[Depends(user_api_key_auth)],
)
async def get_tag_summary(
    start_date: str = Query(description="Start date in YYYY-MM-DD format"),
    end_date: str = Query(description="End date in YYYY-MM-DD format"),
    tag_filter: str | None = Query(
        default=None,
        description="Filter by specific tag (optional)",
    ),
    tag_filters: list[str] | None = Query(
        default=None,
        description="Filter by multiple specific tags (optional, takes precedence over tag_filter)",
    ),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Get summary analytics for tags including unique users, requests, tokens, and spend.

    Args:
        start_date: Start date for the analytics period (YYYY-MM-DD)
        end_date: End date for the analytics period (YYYY-MM-DD)
        tag_filter: Optional filter to specific tag (legacy)
        tag_filters: Optional filter to multiple specific tags (takes precedence over tag_filter)

    Returns:
        TagSummaryResponse: Summary analytics data by tag
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    try:
        # Validate date format
        datetime.strptime(start_date, "%Y-%m-%d")
        datetime.strptime(end_date, "%Y-%m-%d")

        db_response: Final = _TAG_SUMMARY_ROWS.validate_python(
            await database_rows.DailyTagSpendRowsRepository(prisma_client).usage_by_tag(
                start_date, end_date, tag_filters or (), tag_filter or None
            )
        )

        results: Final = [
            TagSummaryMetrics(
                tag=row.tag,
                unique_users=row.unique_users or 0,
                total_requests=int(row.total_requests or 0),
                successful_requests=int(row.successful_requests or 0),
                failed_requests=int(row.failed_requests or 0),
                total_tokens=int(row.total_tokens or 0),
                total_spend=float(row.total_spend or 0.0),
            )
            for row in db_response
        ]

        return TagSummaryResponse(results=results)

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid date format. Use YYYY-MM-DD: {e}",
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch tag summary analytics: {e}",
        )


@router.get(
    "/tag/user-agent/per-user-analytics",
    response_model=PerUserAnalyticsResponse,
    tags=["tag management", "user agent analytics"],
    dependencies=[Depends(user_api_key_auth)],
)
async def get_per_user_analytics(
    tag_filter: str | None = Query(
        default=None,
        description="Filter by specific tag (optional)",
    ),
    tag_filters: list[str] | None = Query(
        default=None,
        description="Filter by multiple specific tags (optional, takes precedence over tag_filter)",
    ),
    page: int = Query(default=1, description="Page number for pagination", ge=1),
    page_size: int = Query(default=50, description="Items per page", ge=1, le=1000),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Get per-user analytics including successful requests, tokens, and spend by individual users.

    This endpoint provides usage metrics broken down by individual users during the last 30 days
    ending on UTC today + 1 day. Without a tag filter each request is counted once. With a tag
    filter a request is counted once per selected tag it carries, since the daily tag rollup
    keeps no per-request data.

    Args:
        tag_filter: Optional filter to specific tag (legacy)
        tag_filters: Optional filter to multiple specific tags (takes precedence over tag_filter)
        page: Page number for pagination
        page_size: Number of items per page

    Returns:
        PerUserAnalyticsResponse: Analytics data broken down by individual users for the last 30 days
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    try:
        # Calculate end_date as UTC today + 1 day
        from datetime import timezone

        end_dt = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
        end_date: Final = end_dt.strftime("%Y-%m-%d")

        # Calculate date range (last 30 days)
        start_dt: Final = end_dt - timedelta(days=30)
        start_date: Final = start_dt.strftime("%Y-%m-%d")

        db_response: Final = _PER_USER_ROWS.validate_python(
            await database_rows.DailyTagSpendRowsRepository(prisma_client).usage_for_selected_tags(
                start_date, end_date, tag_filters or (), tag_filter or None
            )
            if tag_filters or tag_filter
            else await database_rows.DailyUserSpendRowsRepository(prisma_client).usage_with_top_agent(
                start_date, end_date
            )
        )

        user_metrics: Final = [
            PerUserMetrics(
                user_id=row.user_id,
                user_email=row.user_email,
                user_agent=row.user_agent,
                successful_requests=int(row.successful_requests or 0),
                failed_requests=int(row.failed_requests or 0),
                total_requests=int(row.total_requests or 0),
                total_tokens=int(row.total_tokens or 0),
                spend=float(row.spend or 0.0),
            )
            for row in db_response
        ]

        results: Final = sorted(user_metrics, key=lambda x: (-x.successful_requests, x.user_id))

        # Apply pagination
        total_count: Final = len(results)
        total_pages: Final = (total_count + page_size - 1) // page_size
        start_idx: Final = (page - 1) * page_size
        end_idx: Final = start_idx + page_size
        paginated_results: Final = results[start_idx:end_idx]

        return PerUserAnalyticsResponse(
            results=paginated_results,
            total_count=total_count,
            page=page,
            page_size=page_size,
            total_pages=total_pages,
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch per-user analytics: {e}",
        )
