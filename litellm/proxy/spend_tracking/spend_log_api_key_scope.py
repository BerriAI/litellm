"""``LiteLLM_SpendLogs`` has no index on ``"user"`` or ``team_id``, so a read filtered by owner scans the
whole date window. The owner's ``LiteLLM_Daily*Spend`` rows (kept after key deletion) plus their live keys
name every api_key that produced those logs, and ``(api_key, "startTime")`` is indexed. A window reaching days
whose daily rows ``maximum_daily_spend_retention_period`` pruned is read without the key list."""

from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from typing import Final

from pydantic import ConfigDict, TypeAdapter

from litellm.proxy.db.db_transaction_queue.spend_log_cleanup import daily_spend_rollups_pruned_before
from litellm.proxy.utils import PrismaClient, query_raw_within_statement_timeout
from litellm.types.llms.base import LiteLLMBaseModel

SPEND_LOG_API_KEY_SCOPE_MAX_KEYS: Final = 5000
_WHAT: Final = "Spend log key lookup"

_USER_API_KEYS_SQL: Final = """
SELECT DISTINCT api_key FROM (
    SELECT api_key FROM "LiteLLM_DailyUserSpend"
    WHERE user_id = $1 AND date >= $2 AND date <= $3
    UNION ALL
    SELECT token AS api_key FROM "LiteLLM_VerificationToken" WHERE user_id = $1
) owned
LIMIT $4
"""

_TEAM_API_KEYS_SQL: Final = """
SELECT DISTINCT api_key FROM (
    SELECT api_key FROM "LiteLLM_DailyTeamSpend"
    WHERE team_id = ANY($1::text[]) AND date >= $2 AND date <= $3
    UNION ALL
    SELECT token AS api_key FROM "LiteLLM_VerificationToken" WHERE team_id = ANY($1::text[])
) owned
LIMIT $4
"""


class _ApiKeyRow(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    api_key: str


_API_KEY_ROWS: Final = TypeAdapter(tuple[_ApiKeyRow, ...])


def _narrowing_keys(rows: Sequence[Mapping[str, object]]) -> tuple[str, ...] | None:
    """None when the list cannot narrow the read: nothing known about the owner, or too many keys to help."""
    keys: Final = tuple(row.api_key for row in _API_KEY_ROWS.validate_python(rows))
    if not keys or len(keys) > SPEND_LOG_API_KEY_SCOPE_MAX_KEYS:
        return None
    return keys if "" in keys else (*keys, "")


def _daily_dates_around(start: date, end: date) -> tuple[str, str]:
    return (start - timedelta(days=1)).isoformat(), (end + timedelta(days=1)).isoformat()


async def _reads_pruned_days(prisma_client: PrismaClient, first_day: str) -> bool:
    """Ask only after the key lookup. The cleanup records the day before it deletes a row, so a read that starts
    after the lookup sees the day of every delete the lookup could have seen."""
    try:
        pruned_before: Final = await daily_spend_rollups_pruned_before(prisma_client)
    except Exception:  # noqa: BLE001  # without the key list the read is slower and still complete
        return True
    return pruned_before is not None and first_day < pruned_before


async def spend_log_api_keys_for_user(
    prisma_client: PrismaClient, user_id: str, start: date, end: date
) -> tuple[str, ...] | None:
    """The api_keys that can carry this user's spend logs in the window, or None when the list cannot be trusted
    to narrow the read: too many keys to help, or a window reaching days whose daily rows are pruned."""
    first, last = _daily_dates_around(start, end)
    keys: Final = _narrowing_keys(
        await query_raw_within_statement_timeout(
            prisma_client, _USER_API_KEYS_SQL, user_id, first, last, SPEND_LOG_API_KEY_SCOPE_MAX_KEYS + 1, what=_WHAT
        )
    )
    return None if keys is None or await _reads_pruned_days(prisma_client, first) else keys


async def spend_log_api_keys_for_teams(
    prisma_client: PrismaClient, team_ids: Sequence[str], start: date, end: date
) -> tuple[str, ...] | None:
    first, last = _daily_dates_around(start, end)
    keys: Final = _narrowing_keys(
        await query_raw_within_statement_timeout(
            prisma_client,
            _TEAM_API_KEYS_SQL,
            list(team_ids),
            first,
            last,
            SPEND_LOG_API_KEY_SCOPE_MAX_KEYS + 1,
            what=_WHAT,
        )
    )
    return None if keys is None or await _reads_pruned_days(prisma_client, first) else keys
