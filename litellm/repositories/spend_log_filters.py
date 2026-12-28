from datetime import datetime, timedelta, timezone
from typing import Final

from pydantic import BaseModel, Field

from litellm.constants import DAYS_IN_A_MONTH
from litellm.repositories.rust_database import utc_instant


def model_metric_window(
    start: datetime | None, end: datetime | None, days: int = DAYS_IN_A_MONTH
) -> tuple[datetime, datetime]:
    now: Final = datetime.now(timezone.utc)
    return (
        utc_instant(start) if start is not None else now - timedelta(days=days),
        utc_instant(end) if end is not None else now,
    )


class SpendLogFilters(BaseModel, frozen=True, extra="forbid", ser_json_inf_nan="strings"):
    unrestricted: bool
    owner: str | None = None
    teams: tuple[str, ...] = Field(default=(), exclude=True)
    organization_ids: tuple[str, ...] | None = Field(default=None, exclude=True)
    scope_keys: tuple[str, ...] | None = Field(default=None, exclude=True)
    excluded_keys: tuple[str, ...] = Field(default=(), exclude=True)
    start: datetime | None = Field(default=None, exclude=True)
    end: datetime | None = Field(default=None, exclude=True)
    search: str | None = None
    search_all_dates: bool = False
    request_id: str | None = None
    user: str | None = None
    team_id: str | None = None
    api_key: str | None = None
    model: str | None = None
    model_id: str | None = None
    model_group: str | None = None
    end_user: str | None = None
    session_pattern: str | None = None
    row_status: str | None = None
    session_status: str | None = None
    cache_hit: bool | None = None
    span_type: str | None = None
    min_spend: float | None = None
    max_spend: float | None = None
    key_alias: str | None = None
    project_id: str | None = None
    error_code: str | None = None
    error_pattern: str | None = None
    used_client_oauth_token: bool | None = None

    def predicates(self) -> tuple[str, datetime | None, datetime | None]:
        return (
            self.model_dump_json(exclude_none=True),
            utc_instant(self.start) if self.start is not None else None,
            utc_instant(self.end) if self.end is not None else None,
        )

    def scope(self) -> tuple[list[str] | None, list[str] | None, list[str], list[str]]:
        return (
            list(self.organization_ids) if self.organization_ids is not None else None,
            list(self.scope_keys) if self.scope_keys is not None else None,
            list(self.teams),
            list(self.excluded_keys),
        )
