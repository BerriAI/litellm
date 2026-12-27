import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Final

from litellm.constants import CALLBACK_CONFIG_METADATA_SLOTS, PTU_SENTINEL_API_KEY, UNKNOWN_MODEL_SPEND_LOG_MODEL
from litellm.repositories.daily_activity_buckets import UNATTRIBUTED_API_KEY, UNKNOWN_MODEL_GROUP
from litellm.types.proxy.management_endpoints.scim_v2 import SCIM_DIRECTORY_METADATA_KEYS
from litellm.types.repositories.daily_activity import DailyActivityScope, DailyActivityTable


@dataclass(frozen=True, slots=True)
class ExportCursor:
    date: str
    entity_id: str
    group_key: str


def adjust_dates_for_timezone(
    start_date: str,
    end_date: str,
    timezone_offset_minutes: int | None,
    include_current_utc_day: bool = False,
    utc_now: datetime | None = None,
) -> tuple[str, str]:
    if not include_current_utc_day or timezone_offset_minutes is None:
        return start_date, end_date
    now: Final = utc_now if utc_now is not None else datetime.now(timezone.utc)
    caller_local_today: Final = (now - timedelta(minutes=timezone_offset_minutes)).date().isoformat()
    if end_date < caller_local_today:
        return start_date, end_date
    return start_date, max(end_date, now.date().isoformat())


EXPORT_METADATA_DROPPED_KEYS: Final[frozenset[str]] = CALLBACK_CONFIG_METADATA_SLOTS | SCIM_DIRECTORY_METADATA_KEYS


@dataclass(frozen=True, slots=True)
class ActivityFilters:
    scope: DailyActivityScope

    @property
    def table(self) -> DailyActivityTable:
        return self.scope.table

    def arguments(self) -> tuple[str, str, str, list[str] | None, list[str], list[str] | None, str]:
        scope: Final = self.scope
        start, end = adjust_dates_for_timezone(
            scope.start_date, scope.end_date, scope.timezone_offset_minutes, scope.include_current_utc_day
        )
        source: Final = (
            "customer_by_team"
            if self.table is DailyActivityTable.CUSTOMER and scope.team_ids is not None
            else "member"
            if self.table is DailyActivityTable.CUSTOMER_MEMBER
            else self.table.name.lower()
        )
        details: Final = json.dumps(
            {
                "field": scope.entity_id_field,
                "model": scope.model or None,
                "unknown_model": UNKNOWN_MODEL_SPEND_LOG_MODEL,
                "unknown_group": UNKNOWN_MODEL_GROUP,
                "unattributed": UNATTRIBUTED_API_KEY,
                "sentinel": PTU_SENTINEL_API_KEY,
                "app": scope.app_id,
                "app_group": scope.app_group_id,
                **({"team_ids": scope.team_ids} if scope.team_ids is not None else {}),
            }
        )
        return (
            source,
            start,
            end,
            list(scope.entity_ids) if scope.entity_ids is not None else None,
            list(scope.exclude_entity_ids),
            list(scope.api_keys) if scope.api_keys is not None else None,
            details,
        )
