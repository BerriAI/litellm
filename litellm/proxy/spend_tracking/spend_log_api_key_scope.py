"""``LiteLLM_SpendLogs`` has no index on ``"user"`` or ``team_id``, so a read filtered by owner scans the
whole date window. The owner's ``LiteLLM_Daily*Spend`` rows (kept after key deletion) plus their live keys
name every api_key that produced those logs, and ``(api_key, "startTime")`` is indexed."""

from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from typing import Final

from pydantic import ConfigDict, TypeAdapter

from litellm.proxy.utils import PrismaClient, read_spend_rows
from litellm.repositories import rows as database_rows
from litellm.types.llms.base import LiteLLMBaseModel

SPEND_LOG_API_KEY_SCOPE_MAX_KEYS: Final = 5000
_WHAT: Final = "Spend log key lookup"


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


async def spend_log_api_keys_for_user(
    prisma_client: PrismaClient, user_id: str, start: date, end: date
) -> tuple[str, ...] | None:
    """The api_keys that can carry this user's spend logs in the window, or None when there are too many to help."""
    first, last = _daily_dates_around(start, end)
    return _narrowing_keys(
        await read_spend_rows(
            prisma_client,
            lambda tx: database_rows.DailyUserSpendRowsRepository(tx).user_keys_in_window(
                user_id, first, last, SPEND_LOG_API_KEY_SCOPE_MAX_KEYS + 1
            ),
            what=_WHAT,
        )
    )


async def spend_log_api_keys_for_teams(
    prisma_client: PrismaClient, team_ids: Sequence[str], start: date, end: date
) -> tuple[str, ...] | None:
    first, last = _daily_dates_around(start, end)
    return _narrowing_keys(
        await read_spend_rows(
            prisma_client,
            lambda tx: database_rows.DailyTeamSpendRowsRepository(tx).team_keys_in_window(
                list(team_ids), first, last, SPEND_LOG_API_KEY_SCOPE_MAX_KEYS + 1
            ),
            what=_WHAT,
        )
    )
