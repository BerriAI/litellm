import logging
from collections.abc import Awaitable, Callable
from datetime import date
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest

from litellm.proxy.spend_tracking.spend_log_api_key_scope import (
    SPEND_LOG_API_KEY_SCOPE_MAX_KEYS,
    spend_log_api_keys_for_teams,
    spend_log_api_keys_for_user,
)
from tests.unit.proxy.db.fake_prisma_engine import (
    RecordingReadTransaction,
    statement_timeout_error,
    statement_timeout_reads,
)

_PRUNED_BEFORE: Final = "2026-01-30"
_WINDOW_END: Final = date(2026, 2, 20)
_LOOKUP_READS_THE_FIRST_KEPT_DAY: Final = date(2026, 1, 31)
_LOOKUP_READS_THE_LAST_PRUNED_DAY: Final = date(2026, 1, 30)
_NARROWED: Final = ("sk-deleted", "sk-live", "")

OwnerKeys = Callable[[MagicMock, date], Awaitable[tuple[str, ...] | None]]


def _owner_keys(pruned_before: str | Exception | None) -> tuple[MagicMock, AsyncMock, RecordingReadTransaction]:
    prisma: Final = MagicMock()
    lookup: Final = AsyncMock(return_value=[{"api_key": "sk-deleted"}, {"api_key": "sk-live"}])
    return prisma, lookup, statement_timeout_reads(prisma, lookup, daily_rows_pruned_before=pruned_before)


async def _user_keys(prisma: MagicMock, start: date) -> tuple[str, ...] | None:
    return await spend_log_api_keys_for_user(prisma, "alice", start, _WINDOW_END)


async def _team_keys(prisma: MagicMock, start: date) -> tuple[str, ...] | None:
    return await spend_log_api_keys_for_teams(prisma, ("team1",), start, _WINDOW_END)


@pytest.mark.asyncio
@pytest.mark.parametrize("owner_keys", [_user_keys, _team_keys])
@pytest.mark.parametrize("start", [date(2026, 2, 1), _LOOKUP_READS_THE_FIRST_KEPT_DAY])
async def test_a_window_whose_daily_rows_are_all_kept_is_narrowed_to_the_owners_keys(
    owner_keys: OwnerKeys, start: date
):
    prisma, lookup, _ = _owner_keys(_PRUNED_BEFORE)

    assert await owner_keys(prisma, start) == _NARROWED
    assert lookup.await_args.args[2] >= _PRUNED_BEFORE


@pytest.mark.asyncio
@pytest.mark.parametrize("owner_keys", [_user_keys, _team_keys])
@pytest.mark.parametrize("start", [_LOOKUP_READS_THE_LAST_PRUNED_DAY, date(2026, 1, 29), date(2025, 6, 1)])
async def test_a_window_whose_lookup_reads_a_pruned_day_is_not_narrowed(owner_keys: OwnerKeys, start: date):
    prisma, _, _ = _owner_keys(_PRUNED_BEFORE)

    assert await owner_keys(prisma, start) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("owner_keys", "owner"), [(_user_keys, "alice"), (_team_keys, ["team1"])], ids=["user", "teams"]
)
async def test_with_no_day_recorded_any_window_is_narrowed_by_the_one_lookup_it_always_sent(
    owner_keys: OwnerKeys, owner: object
):
    prisma, lookup, transaction = _owner_keys(None)

    assert await owner_keys(prisma, date(2000, 1, 1)) == _NARROWED
    assert [call.args[1:] for call in lookup.await_args_list] == [
        (owner, "1999-12-31", "2026-02-21", SPEND_LOG_API_KEY_SCOPE_MAX_KEYS + 1)
    ]
    assert transaction.pruned_before_reads == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("owner_keys", [_user_keys, _team_keys])
async def test_an_owner_with_no_known_key_is_not_narrowed_without_reading_the_recorded_day(owner_keys: OwnerKeys):
    prisma: Final = MagicMock()
    transaction: Final = statement_timeout_reads(
        prisma, AsyncMock(return_value=[]), daily_rows_pruned_before=RuntimeError("database is down")
    )

    assert await owner_keys(prisma, date(2026, 2, 1)) is None
    assert transaction.pruned_before_reads == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("owner_keys", [_user_keys, _team_keys])
async def test_a_window_the_cleanup_prunes_while_its_keys_are_looked_up_is_not_narrowed(owner_keys: OwnerKeys):
    prisma: Final = MagicMock()

    async def lookup_then_cleanup(sql: str, *args: object) -> list[dict[str, str]]:
        transaction.daily_rows_pruned_before = "2026-02-10"
        return [{"api_key": "sk-live"}]

    transaction: Final = statement_timeout_reads(prisma, AsyncMock(side_effect=lookup_then_cleanup))

    assert await owner_keys(prisma, date(2026, 2, 1)) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("owner_keys", [_user_keys, _team_keys])
@pytest.mark.parametrize("failure", [RuntimeError("database is down"), statement_timeout_error()])
async def test_a_window_is_not_narrowed_when_the_recorded_day_cannot_be_read(owner_keys: OwnerKeys, failure: Exception):
    prisma, _, _ = _owner_keys(failure)

    assert await owner_keys(prisma, date(2026, 2, 1)) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("owner_keys", [_user_keys, _team_keys])
@pytest.mark.parametrize("pruned_before", [_PRUNED_BEFORE, "2026-02-10", None, RuntimeError("database is down")])
async def test_deciding_whether_to_narrow_a_read_logs_nothing(
    caplog: pytest.LogCaptureFixture, owner_keys: OwnerKeys, pruned_before: str | Exception | None
):
    prisma, _, _ = _owner_keys(pruned_before)

    with caplog.at_level(logging.DEBUG), caplog.at_level(logging.DEBUG, logger="LiteLLM Proxy"):
        await owner_keys(prisma, date(2026, 2, 1))

    assert [record.getMessage() for record in caplog.records] == []
