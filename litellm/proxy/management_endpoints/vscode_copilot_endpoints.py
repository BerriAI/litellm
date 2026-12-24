"""Admin data for the VS Code + Copilot rollout page: who uses the LiteLLM VS Code extension, and its spend by team.

Every request carries a bare ``User-Agent: litellm-vscode`` tag, so the daily tag rollup holds the extension's
traffic per key, model and endpoint. That rollup has no user or team column, so each of its rows is matched to the
daily user and team rollups of the same key, day, model, provider, MCP tool and endpoint, which works the same for
virtual keys and for SSO sessions (logged under ``cli-session-<user_id>``, a key with no ``LiteLLM_VerificationToken``
row). When one of those groups holds several users or teams, its traffic is split by their request counts. Traffic
logged with no key at all names nobody, so it is reported under no team and no developer.
"""

from datetime import date, datetime, timedelta, timezone
from enum import Enum
from typing import TYPE_CHECKING, Annotated, Final

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, TypeAdapter

from litellm.proxy._types import CommonProxyErrors, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.credential_endpoints.user_provider_credentials import per_user_credential_names
from litellm.proxy.utils import query_raw_rows

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

router: Final = APIRouter()

VSCODE_EXTENSION_USER_AGENT_TAG: Final = "User-Agent: litellm-vscode"
DEFAULT_PERIOD_DAYS: Final = 30
MAX_PERIOD_DAYS: Final = 366
_ADMIN_VIEW_ROLES: Final = frozenset({LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY})


class DeveloperStatus(str, Enum):
    CONNECTED = "connected"
    SEAT_NOT_CONNECTED = "seat_not_connected"
    FAILING = "failing"


class VSCodeCopilotTeam(BaseModel):
    model_config = ConfigDict(frozen=True)

    team_id: str
    team_alias: str | None = None


class VSCodeCopilotDeveloper(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str
    user_email: str | None = None
    user_alias: str | None = None
    teams: tuple[VSCodeCopilotTeam, ...]
    extension_version: str | None = None
    status: DeveloperStatus
    requests: int
    spend: float
    last_active_date: str
    last_active_day_failed_requests: int
    last_request_at: datetime | None = None


class VSCodeCopilotDevelopersResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    start_date: str
    end_date: str
    copilot_seat_required: bool
    developers: tuple[VSCodeCopilotDeveloper, ...]


class VSCodeCopilotTeamSpend(BaseModel):
    model_config = ConfigDict(frozen=True)

    team_id: str | None = None
    team_alias: str | None = None
    developers: int
    requests: int
    spend: float


class VSCodeCopilotTeamSpendResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    start_date: str
    end_date: str
    teams: tuple[VSCodeCopilotTeamSpend, ...]


class _DeveloperRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str
    user_email: str | None = None
    user_alias: str | None = None
    team_ids: tuple[str, ...] = ()
    team_aliases: tuple[str | None, ...] = ()
    extension_version: str | None = None
    requests: float
    spend: float
    last_active_date: str
    last_request_at: datetime | None = None
    last_day_successful: float
    last_day_failed: float
    seat_connected: bool


class _TeamSpendRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    team_id: str | None = None
    team_alias: str | None = None
    developers: int
    requests: float
    spend: float


_DEVELOPER_ROWS: Final = TypeAdapter(tuple[_DeveloperRow, ...])
_TEAM_SPEND_ROWS: Final = TypeAdapter(tuple[_TeamSpendRow, ...])

_SAME_GRAIN: Final = """{alias}.date = client.date AND {alias}.api_key = client.api_key
        AND {alias}.model IS NOT DISTINCT FROM client.model
        AND {alias}.custom_llm_provider IS NOT DISTINCT FROM client.custom_llm_provider
        AND {alias}.mcp_namespaced_tool_name IS NOT DISTINCT FROM client.mcp_namespaced_tool_name
        AND {alias}.endpoint IS NOT DISTINCT FROM client.endpoint"""

_CLIENT_TRAFFIC: Final = f"""
client AS (
    SELECT id, date, api_key, model, custom_llm_provider, mcp_namespaced_tool_name, endpoint,
           spend, api_requests, successful_requests, failed_requests, updated_at
    FROM "LiteLLM_DailyTagSpend"
    WHERE tag = $1 AND date >= $2 AND date <= $3
),
user_share AS (
    SELECT client.id, u.user_id,
           COALESCE(
               u.api_requests::float8 / NULLIF(SUM(u.api_requests) OVER (PARTITION BY client.id), 0),
               1.0 / COUNT(*) OVER (PARTITION BY client.id)
           ) AS share
    FROM client
    JOIN "LiteLLM_DailyUserSpend" u ON {_SAME_GRAIN.format(alias="u")}
    WHERE client.api_key <> '' AND u.user_id IS NOT NULL AND u.user_id <> ''
),
team_share AS (
    SELECT client.id, t.team_id,
           COALESCE(
               t.api_requests::float8 / NULLIF(SUM(t.api_requests) OVER (PARTITION BY client.id), 0),
               1.0 / COUNT(*) OVER (PARTITION BY client.id)
           ) AS share
    FROM client
    JOIN "LiteLLM_DailyTeamSpend" t ON {_SAME_GRAIN.format(alias="t")}
    WHERE client.api_key <> '' AND t.team_id IS NOT NULL AND t.team_id <> ''
)"""

_DEVELOPERS_QUERY: Final = f"""
WITH {_CLIENT_TRAFFIC},
per_user AS (
    SELECT us.user_id,
           SUM(client.api_requests * us.share) AS requests,
           SUM(client.spend * us.share) AS spend,
           MAX(client.date) AS last_active_date,
           MAX(client.updated_at) AS last_request_at
    FROM client JOIN user_share us ON us.id = client.id
    GROUP BY us.user_id
),
last_day AS (
    SELECT us.user_id,
           SUM(client.successful_requests * us.share) AS successful,
           SUM(client.failed_requests * us.share) AS failed
    FROM client
    JOIN user_share us ON us.id = client.id
    JOIN per_user pu ON pu.user_id = us.user_id AND pu.last_active_date = client.date
    GROUP BY us.user_id
),
user_team AS (
    SELECT DISTINCT us.user_id, ts.team_id, team.team_alias
    FROM user_share us
    JOIN team_share ts ON ts.id = us.id
    LEFT JOIN "LiteLLM_TeamTable" team ON team.team_id = ts.team_id
),
user_teams AS (
    SELECT user_id,
           array_agg(team_id ORDER BY team_id) AS team_ids,
           array_agg(team_alias ORDER BY team_id) AS team_aliases
    FROM user_team
    GROUP BY user_id
),
latest_version AS (
    SELECT DISTINCT ON (us.user_id) us.user_id, substr(v.tag, length($1) + 2) AS extension_version
    FROM client
    JOIN user_share us ON us.id = client.id
    JOIN "LiteLLM_DailyTagSpend" v ON {_SAME_GRAIN.format(alias="v")}
    WHERE left(v.tag, length($1) + 1) = $1 || '/'
    ORDER BY us.user_id, v.date DESC, v.updated_at DESC, v.tag DESC
)
SELECT pu.user_id, profile.user_email, profile.user_alias,
       COALESCE(ut.team_ids, '{{}}') AS team_ids, COALESCE(ut.team_aliases, '{{}}') AS team_aliases,
       latest_version.extension_version, pu.requests, pu.spend, pu.last_active_date, pu.last_request_at,
       COALESCE(ld.successful, 0) AS last_day_successful, COALESCE(ld.failed, 0) AS last_day_failed,
       EXISTS (
           SELECT 1 FROM "LiteLLM_UserProviderCredentials" seat
           WHERE seat.user_id = pu.user_id AND seat.credential_name = ANY($4::text[])
       ) AS seat_connected
FROM per_user pu
LEFT JOIN "LiteLLM_UserTable" profile ON profile.user_id = pu.user_id
LEFT JOIN last_day ld ON ld.user_id = pu.user_id
LEFT JOIN user_teams ut ON ut.user_id = pu.user_id
LEFT JOIN latest_version ON latest_version.user_id = pu.user_id
ORDER BY pu.last_request_at DESC NULLS LAST, pu.user_id
"""

_TEAM_SPEND_QUERY: Final = f"""
WITH {_CLIENT_TRAFFIC},
weighted AS (
    SELECT ts.team_id, us.user_id,
           COALESCE(ts.share, 1) * COALESCE(us.share, 1) AS share,
           client.spend, client.api_requests
    FROM client
    LEFT JOIN team_share ts ON ts.id = client.id
    LEFT JOIN user_share us ON us.id = client.id
)
SELECT weighted.team_id, team.team_alias,
       COUNT(DISTINCT weighted.user_id)::int AS developers,
       SUM(weighted.api_requests * weighted.share) AS requests,
       SUM(weighted.spend * weighted.share) AS spend
FROM weighted
LEFT JOIN "LiteLLM_TeamTable" team ON team.team_id = weighted.team_id
GROUP BY weighted.team_id, team.team_alias
ORDER BY spend DESC, weighted.team_id NULLS LAST
"""


def developer_status(row: _DeveloperRow, copilot_seat_required: bool) -> DeveloperStatus:
    if row.last_day_failed > 0 and row.last_day_successful <= 0:
        return DeveloperStatus.FAILING
    if copilot_seat_required and not row.seat_connected:
        return DeveloperStatus.SEAT_NOT_CONNECTED
    return DeveloperStatus.CONNECTED


def reporting_period(start_date: date | None, end_date: date | None, today: date) -> tuple[str, str]:
    end: Final = end_date or today
    start: Final = start_date or end - timedelta(days=DEFAULT_PERIOD_DAYS - 1)
    if start > end:
        raise HTTPException(status_code=400, detail="start_date must be on or before end_date")
    if (end - start).days >= MAX_PERIOD_DAYS:
        raise HTTPException(status_code=400, detail=f"the period can span at most {MAX_PERIOD_DAYS} days")
    return start.isoformat(), end.isoformat()


def _require_admin_view(user_api_key_dict: UserAPIKeyAuth) -> None:
    if user_api_key_dict.user_role not in _ADMIN_VIEW_ROLES:
        raise HTTPException(status_code=403, detail="Only proxy admins can view VS Code extension rollout data")


def _connected_prisma_client() -> "PrismaClient":
    from litellm.proxy.proxy_server import prisma_client  # noqa: PLC0415  # circular import at module load

    if prisma_client is None:
        raise HTTPException(status_code=500, detail={"error": CommonProxyErrors.db_not_connected_error.value})
    return prisma_client


def _developer(row: _DeveloperRow, copilot_seat_required: bool) -> VSCodeCopilotDeveloper:
    return VSCodeCopilotDeveloper(
        user_id=row.user_id,
        user_email=row.user_email,
        user_alias=row.user_alias,
        teams=tuple(
            VSCodeCopilotTeam(team_id=team_id, team_alias=team_alias)
            for team_id, team_alias in zip(row.team_ids, row.team_aliases, strict=True)
        ),
        extension_version=row.extension_version,
        status=developer_status(row, copilot_seat_required),
        requests=round(row.requests),
        spend=row.spend,
        last_active_date=row.last_active_date,
        last_active_day_failed_requests=round(row.last_day_failed),
        last_request_at=row.last_request_at,
    )


@router.get(
    "/vscode-copilot/developers",
    tags=["VS Code extension rollout"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=VSCodeCopilotDevelopersResponse,
)
async def list_vscode_copilot_developers(
    start_date: Annotated[
        date | None, Query(description="First UTC day of the period (YYYY-MM-DD), 30 days before end")
    ] = None,
    end_date: Annotated[
        date | None, Query(description="Last UTC day of the period (YYYY-MM-DD), today by default")
    ] = None,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),  # noqa: B008  # FastAPI resolves the dependency from the default
) -> VSCodeCopilotDevelopersResponse:
    """Every developer who used the LiteLLM VS Code extension in the period, with team, extension version,
    status and last request. ``failing`` means every request on their last active day failed, and
    ``seat_not_connected`` means the gateway serves models on per-user GitHub Copilot seats and the developer
    connected none of them."""
    _require_admin_view(user_api_key_dict)
    period_start, period_end = reporting_period(start_date, end_date, datetime.now(timezone.utc).date())
    seat_credentials: Final = per_user_credential_names()
    rows: Final = _DEVELOPER_ROWS.validate_python(
        await query_raw_rows(
            _connected_prisma_client().db,
            _DEVELOPERS_QUERY,
            VSCODE_EXTENSION_USER_AGENT_TAG,
            period_start,
            period_end,
            list(seat_credentials),
        )
    )
    copilot_seat_required: Final = len(seat_credentials) > 0
    return VSCodeCopilotDevelopersResponse(
        start_date=period_start,
        end_date=period_end,
        copilot_seat_required=copilot_seat_required,
        developers=tuple(_developer(row, copilot_seat_required) for row in rows),
    )


@router.get(
    "/vscode-copilot/team-spend",
    tags=["VS Code extension rollout"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=VSCodeCopilotTeamSpendResponse,
)
async def vscode_copilot_team_spend(
    start_date: Annotated[
        date | None, Query(description="First UTC day of the period (YYYY-MM-DD), 30 days before end")
    ] = None,
    end_date: Annotated[
        date | None, Query(description="Last UTC day of the period (YYYY-MM-DD), today by default")
    ] = None,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),  # noqa: B008  # FastAPI resolves the dependency from the default
) -> VSCodeCopilotTeamSpendResponse:
    """The LiteLLM VS Code extension's spend, requests and developers per team in the period. Traffic from a
    key or session with no team is reported under a row whose ``team_id`` is null."""
    _require_admin_view(user_api_key_dict)
    period_start, period_end = reporting_period(start_date, end_date, datetime.now(timezone.utc).date())
    rows: Final = _TEAM_SPEND_ROWS.validate_python(
        await query_raw_rows(
            _connected_prisma_client().db,
            _TEAM_SPEND_QUERY,
            VSCODE_EXTENSION_USER_AGENT_TAG,
            period_start,
            period_end,
        )
    )
    return VSCodeCopilotTeamSpendResponse(
        start_date=period_start,
        end_date=period_end,
        teams=tuple(
            VSCodeCopilotTeamSpend(
                team_id=row.team_id,
                team_alias=row.team_alias,
                developers=row.developers,
                requests=round(row.requests),
                spend=row.spend,
            )
            for row in rows
        ),
    )
