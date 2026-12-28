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
from typing import TYPE_CHECKING, Final

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import ConfigDict, TypeAdapter

from litellm.constants import JWT_SESSION_KEY_HASHED_USER_ID_PREFIX, JWT_SESSION_KEY_PREFIX
from litellm.types.llms.base import LiteLLMBaseModel

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

from litellm.proxy._types import CommonProxyErrors, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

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

_JWT_USER_ID: Final = f"substr(dts.api_key, {len(JWT_SESSION_KEY_PREFIX) + 2})"
_NAMES_A_JWT_USER: Final = (
    f"dts.api_key LIKE '{JWT_SESSION_KEY_PREFIX}-%' "
    f"AND dts.api_key NOT LIKE '{JWT_SESSION_KEY_PREFIX}-{JWT_SESSION_KEY_HASHED_USER_ID_PREFIX}%'"
)


def _usage_by_user(rollup: str, where: str, *, columns: tuple[str, ...] = (), totals: tuple[str, ...] = ()) -> str:
    """SQL for a rollup's rows with the user behind each key, summed per user and ``columns`` when given ``totals``.

    A virtual key's user comes from the key table. A JWT request has no key row, so its user is read from the key's
    name. A user with both gets rows from each select. They stay separate because resolving both in one select slows
    the query down for deployments that have no JWT traffic.
    """
    selected: Final = "".join(f", {column}" for column in (*columns, *totals))
    group_columns: Final = "".join(f", {column}" for column in columns)
    return f"""
        SELECT vt.user_id{selected}
        FROM "{rollup}" dts
        JOIN "LiteLLM_VerificationToken" vt ON vt.token = dts.api_key
        {where} AND vt.user_id IS NOT NULL
        {f"GROUP BY vt.user_id{group_columns}" if totals else ""}
        UNION ALL
        SELECT {_JWT_USER_ID} AS user_id{selected}
        FROM "{rollup}" dts
        {where} AND {_NAMES_A_JWT_USER}
        {f"GROUP BY dts.api_key{group_columns}" if totals else ""}
    """


def _per_user_tag_condition(tag_filter: str | None, tag_filters: list[str] | None) -> tuple[str | None, list[str]]:
    if tag_filters:
        return "(" + " OR ".join(f"dts.tag = ${index}" for index in range(3, 3 + len(tag_filters))) + ")", tag_filters
    if tag_filter:
        return "strpos(dts.tag, $3) > 0", [tag_filter]
    return None, []


async def _query_raw(prisma_client: "PrismaClient", sql_query: str, *params: object) -> object:
    from litellm.proxy.utils import query_raw_rows

    return await query_raw_rows(prisma_client.db, sql_query, *params)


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
        sql_query: Final = f"""
        SELECT 
            dts.tag,
            COUNT(*) as usage_count
        FROM "LiteLLM_DailyTagSpend" dts
        WHERE dts.tag LIKE 'User-Agent:%' OR dts.tag NOT LIKE '%:%'
        GROUP BY dts.tag
        ORDER BY usage_count DESC
        LIMIT {MAX_TAGS}
        """

        db_response: Final = _DISTINCT_TAG_ROWS.validate_python(await _query_raw(prisma_client, sql_query))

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

        # Build SQL query with optional tag filter(s)
        where_clause = "WHERE dts.date >= $1 AND dts.date <= $2"
        params: Final = [start_date, end_date]

        # Handle multiple tag filters (takes precedence over single tag filter)
        if tag_filters and len(tag_filters) > 0:
            tag_conditions: Final[list[str]] = []
            for i, tag in enumerate(tag_filters):
                param_index = len(params) + 1
                tag_conditions.append(f"dts.tag = ${param_index}")
                params.append(tag)
            where_clause += f" AND ({' OR '.join(tag_conditions)})"
        elif tag_filter:
            where_clause += " AND dts.tag ILIKE $3"
            params.append(f"%{tag_filter}%")

        daily_users: Final = _usage_by_user("LiteLLM_DailyTagSpend", where_clause, columns=("dts.tag", "dts.date"))
        sql_query: Final = f"""
        SELECT 
            by_user.tag,
            by_user.date,
            COUNT(DISTINCT by_user.user_id) as active_users
        FROM ({daily_users}) by_user
        GROUP BY by_user.tag, by_user.date
        ORDER BY by_user.date DESC, active_users DESC
        """

        db_response: Final = _ACTIVE_USERS_ROWS.validate_python(await _query_raw(prisma_client, sql_query, *params))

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

        # Build SQL query with optional tag filter(s)
        where_clause = "WHERE dts.date >= $1 AND dts.date <= $2"
        params: Final = [start_date, end_date]

        # Handle multiple tag filters (takes precedence over single tag filter)
        if tag_filters and len(tag_filters) > 0:
            tag_conditions: Final[list[str]] = []
            for i, tag in enumerate(tag_filters):
                param_index = len(params) + 1
                tag_conditions.append(f"dts.tag = ${param_index}")
                params.append(tag)
            where_clause += f" AND ({' OR '.join(tag_conditions)})"
        elif tag_filter:
            where_clause += " AND dts.tag ILIKE $3"
            params.append(f"%{tag_filter}%")

        daily_users: Final = _usage_by_user("LiteLLM_DailyTagSpend", where_clause, columns=("dts.tag", "dts.date"))
        # Use window function to group by weeks with clear week numbering
        sql_query: Final = f"""
        WITH weekly_data AS (
            SELECT 
                by_user.tag,
                by_user.date,
                by_user.user_id,
                -- Calculate week number (0 = Week 1 most recent, 1 = Week 2, etc.)
                FLOOR((DATE '{end_date}' - by_user.date::date) / 7) as week_offset
            FROM ({daily_users}) by_user
        )
        SELECT 
            tag,
            COUNT(DISTINCT user_id) as active_users,
            -- Week identifier with month and day (Week 1 (earliest), Week 2, etc.)
            'Week ' || ({MAX_WEEKS} - week_offset)::text || ' (' || 
            TO_CHAR(DATE '{end_date}' - (week_offset * 7 || ' days')::interval - '6 days'::interval, 'Mon DD') || ')' as date,
            -- Calculate week start and end dates for each week
            (DATE '{end_date}' - (week_offset * 7 || ' days')::interval - '6 days'::interval)::text as period_start,
            (DATE '{end_date}' - (week_offset * 7 || ' days')::interval)::text as period_end,
            week_offset
        FROM weekly_data
        WHERE week_offset < {MAX_WEEKS}
        GROUP BY tag, week_offset
        ORDER BY week_offset DESC, active_users DESC
        """

        db_response: Final = _ACTIVE_USERS_ROWS.validate_python(await _query_raw(prisma_client, sql_query, *params))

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

        # Build SQL query with optional tag filter(s)
        where_clause = "WHERE dts.date >= $1 AND dts.date <= $2"
        params: Final = [start_date, end_date]

        # Handle multiple tag filters (takes precedence over single tag filter)
        if tag_filters and len(tag_filters) > 0:
            tag_conditions: Final[list[str]] = []
            for i, tag in enumerate(tag_filters):
                param_index = len(params) + 1
                tag_conditions.append(f"dts.tag = ${param_index}")
                params.append(tag)
            where_clause += f" AND ({' OR '.join(tag_conditions)})"
        elif tag_filter:
            where_clause += " AND dts.tag ILIKE $3"
            params.append(f"%{tag_filter}%")

        daily_users: Final = _usage_by_user("LiteLLM_DailyTagSpend", where_clause, columns=("dts.tag", "dts.date"))
        # Use window function to group by months (30-day periods) with clear month numbering
        sql_query: Final = f"""
        WITH monthly_data AS (
            SELECT 
                by_user.tag,
                by_user.date,
                by_user.user_id,
                -- Calculate month number (0 = Month 1 most recent, 1 = Month 2, etc.)
                FLOOR((DATE '{end_date}' - by_user.date::date) / 30) as month_offset
            FROM ({daily_users}) by_user
        )
        SELECT 
            tag,
            COUNT(DISTINCT user_id) as active_users,
            -- Month identifier with month name (Month 1 (earliest), Month 2, etc.)
            'Month ' || ({MAX_MONTHS} - month_offset)::text || ' (' || 
            TO_CHAR(DATE '{end_date}' - (month_offset * 30 || ' days')::interval - '29 days'::interval, 'Mon') || ')' as date,
            -- Calculate month start and end dates for each month
            (DATE '{end_date}' - (month_offset * 30 || ' days')::interval - '29 days'::interval)::text as period_start,
            (DATE '{end_date}' - (month_offset * 30 || ' days')::interval)::text as period_end,
            month_offset
        FROM monthly_data
        WHERE month_offset < {MAX_MONTHS}
        GROUP BY tag, month_offset
        ORDER BY month_offset DESC, active_users DESC
        """

        db_response: Final = _ACTIVE_USERS_ROWS.validate_python(await _query_raw(prisma_client, sql_query, *params))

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

        # Build SQL query with optional tag filter(s)
        where_clause = "WHERE dts.date >= $1 AND dts.date <= $2"
        params: Final = [start_date, end_date]

        # Handle multiple tag filters (takes precedence over single tag filter)
        if tag_filters and len(tag_filters) > 0:
            tag_conditions: Final[list[str]] = []
            for i, tag in enumerate(tag_filters):
                param_index = len(params) + 1
                tag_conditions.append(f"dts.tag = ${param_index}")
                params.append(tag)
            where_clause += f" AND ({' OR '.join(tag_conditions)})"
        elif tag_filter:
            where_clause += " AND dts.tag ILIKE $3"
            params.append(f"%{tag_filter}%")

        sql_query: Final = f"""
        WITH tag_keys AS (
            SELECT
                dts.tag,
                dts.api_key,
                SUM(dts.api_requests) as total_requests,
                SUM(dts.successful_requests) as successful_requests,
                SUM(dts.failed_requests) as failed_requests,
                SUM(dts.prompt_tokens + dts.completion_tokens) as total_tokens,
                SUM(dts.spend) as total_spend
            FROM "LiteLLM_DailyTagSpend" dts
            {where_clause}
            GROUP BY dts.tag, dts.api_key
        ),
        tag_users AS (
            SELECT by_user.tag, COUNT(DISTINCT by_user.user_id) as unique_users
            FROM ({_usage_by_user("tag_keys", "WHERE TRUE", columns=("dts.tag",))}) by_user
            GROUP BY by_user.tag
        ),
        tag_totals AS (
            SELECT
                tag,
                SUM(total_requests) as total_requests,
                SUM(successful_requests) as successful_requests,
                SUM(failed_requests) as failed_requests,
                SUM(total_tokens) as total_tokens,
                SUM(total_spend) as total_spend
            FROM tag_keys
            GROUP BY tag
        )
        SELECT tag_totals.*, tag_users.unique_users
        FROM tag_totals
        LEFT JOIN tag_users ON tag_users.tag = tag_totals.tag
        ORDER BY tag_totals.total_requests DESC
        """

        db_response: Final = _TAG_SUMMARY_ROWS.validate_python(await _query_raw(prisma_client, sql_query, *params))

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

        tag_condition, tag_params = _per_user_tag_condition(tag_filter, tag_filters)
        params: Final = [start_date, end_date, *tag_params]

        where_clause: Final = "WHERE dts.date >= $1 AND dts.date <= $2" + (
            f" AND {tag_condition}" if tag_condition else ""
        )
        usage_totals: Final = _usage_by_user(
            "LiteLLM_DailyTagSpend" if tag_condition else "LiteLLM_DailyUserSpend",
            where_clause,
            totals=(
                "SUM(dts.successful_requests) AS successful_requests",
                "SUM(dts.failed_requests) AS failed_requests",
                "SUM(dts.api_requests) AS total_requests",
                "SUM(dts.prompt_tokens + dts.completion_tokens) AS total_tokens",
                "SUM(dts.spend) AS spend",
            ),
        )
        tag_requests: Final = _usage_by_user(
            "LiteLLM_DailyTagSpend",
            where_clause,
            columns=("dts.tag",),
            totals=("SUM(dts.api_requests) AS requests",),
        )
        sql_query: Final = f"""
        WITH user_totals AS (
            SELECT
                by_user.user_id,
                SUM(by_user.successful_requests) AS successful_requests,
                SUM(by_user.failed_requests) AS failed_requests,
                SUM(by_user.total_requests) AS total_requests,
                SUM(by_user.total_tokens) AS total_tokens,
                SUM(by_user.spend) AS spend
            FROM ({usage_totals}) by_user
            WHERE by_user.user_id <> ''
            GROUP BY by_user.user_id
        ),
        top_tag AS (
            SELECT DISTINCT ON (by_user.user_id) by_user.user_id, by_user.tag
            FROM ({tag_requests}) by_user
            WHERE by_user.user_id <> ''
            GROUP BY by_user.user_id, by_user.tag
            ORDER BY
                by_user.user_id,
                {"" if tag_condition else "(by_user.tag LIKE 'User-Agent:%') DESC,"}
                SUM(by_user.requests) DESC,
                by_user.tag
        )
        SELECT
            ut.user_id,
            u.user_email,
            tt.tag AS user_agent,
            ut.successful_requests,
            ut.failed_requests,
            ut.total_requests,
            ut.total_tokens,
            ut.spend
        FROM user_totals ut
        LEFT JOIN "LiteLLM_UserTable" u ON u.user_id = ut.user_id
        JOIN top_tag tt ON tt.user_id = ut.user_id
        """

        db_response: Final = _PER_USER_ROWS.validate_python(await _query_raw(prisma_client, sql_query, *params))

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
