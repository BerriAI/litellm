import logging
from collections.abc import Callable
from datetime import date, datetime, timezone
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest

from litellm.proxy.db.db_transaction_queue.spend_log_cleanup import SpendLogCleanup
from litellm.proxy.spend_tracking.spend_log_api_key_scope import (
    spend_log_api_keys_for_teams,
    spend_log_api_keys_for_user,
)
from tests.unit.proxy.db.fake_prisma_engine import statement_timeout_reads

_NOW: Final = datetime(2026, 3, 1, 12, tzinfo=timezone.utc)
_THIRTY_DAYS: Final = {"maximum_daily_spend_retention_period": "30d"}
_FIRST_KEPT_DAY: Final = date(2026, 1, 30)
_LAST_PRUNED_DAY: Final = date(2026, 1, 29)


def _kept_from(settings: dict[str, object]) -> Callable[[], str | None]:
    return lambda: SpendLogCleanup.daily_spend_cutoff_day(settings, _NOW)


def _owner_keys() -> tuple[MagicMock, AsyncMock]:
    prisma: Final = MagicMock()
    lookup: Final = AsyncMock(return_value=[{"api_key": "sk-deleted"}, {"api_key": "sk-live"}])
    statement_timeout_reads(prisma, lookup)
    return prisma, lookup


async def _user_keys(prisma: MagicMock, start: date, kept_from: Callable[[], str | None]) -> tuple[str, ...] | None:
    return await spend_log_api_keys_for_user(prisma, "alice", start, date(2026, 2, 20), daily_rows_kept_from=kept_from)


async def _team_keys(prisma: MagicMock, start: date, kept_from: Callable[[], str | None]) -> tuple[str, ...] | None:
    return await spend_log_api_keys_for_teams(
        prisma, ("team1",), start, date(2026, 2, 20), daily_rows_kept_from=kept_from
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("owner_keys", [_user_keys, _team_keys])
@pytest.mark.parametrize("start", [date(2026, 2, 1), date(2026, 1, 31)])
async def test_a_window_whose_daily_rows_are_all_kept_is_narrowed_to_the_owners_keys(owner_keys, start):
    prisma, lookup = _owner_keys()

    assert await owner_keys(prisma, start, _kept_from(_THIRTY_DAYS)) == ("sk-deleted", "sk-live", "")
    assert lookup.await_args.args[2] >= _FIRST_KEPT_DAY.isoformat()


@pytest.mark.asyncio
@pytest.mark.parametrize("owner_keys", [_user_keys, _team_keys])
@pytest.mark.parametrize("start", [_FIRST_KEPT_DAY, _LAST_PRUNED_DAY, date(2025, 6, 1)])
async def test_a_window_whose_lookup_would_read_a_pruned_day_is_not_narrowed_and_skips_the_lookup(owner_keys, start):
    prisma, lookup = _owner_keys()

    assert await owner_keys(prisma, start, _kept_from(_THIRTY_DAYS)) is None
    assert lookup.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("owner_keys", [_user_keys, _team_keys])
@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"maximum_daily_spend_retention_period": None},
        {"maximum_daily_spend_retention_period": "soon"},
        {"maximum_daily_spend_retention_period": 1.5},
        {"maximum_daily_spend_retention_period": "999999d"},
        {"maximum_daily_spend_retention_period": "9999999d"},
        {"maximum_daily_spend_retention_period": 1000000000},
        {"maximum_daily_tag_spend_retention_period": "30d", "maximum_spend_logs_retention_period": "30d"},
    ],
)
async def test_an_old_window_stays_narrowed_when_no_daily_spend_retention_prunes_rows(owner_keys, settings):
    prisma, _ = _owner_keys()

    assert await owner_keys(prisma, date(2025, 6, 1), _kept_from(settings)) == ("sk-deleted", "sk-live", "")


@pytest.mark.asyncio
@pytest.mark.parametrize("owner_keys", [_user_keys, _team_keys])
@pytest.mark.parametrize(
    "settings",
    [
        _THIRTY_DAYS,
        {"maximum_daily_spend_retention_period": 30},
        {"maximum_daily_spend_retention_period": "soon"},
        {"maximum_daily_spend_retention_period": "999999d"},
        {},
    ],
)
async def test_deciding_whether_to_narrow_a_read_logs_nothing(caplog, owner_keys, settings):
    prisma, _ = _owner_keys()

    with caplog.at_level(logging.DEBUG, logger="LiteLLM Proxy"):
        await owner_keys(prisma, date(2026, 2, 1), _kept_from(settings))

    assert [record.getMessage() for record in caplog.records if record.name == "LiteLLM Proxy"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("live_settings", "expected"),
    [({"maximum_daily_spend_retention_period": "30d"}, None), ({}, ("sk-deleted", "sk-live", ""))],
)
async def test_the_default_cutoff_follows_the_live_general_settings(monkeypatch, live_settings, expected):
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", live_settings)
    prisma, _ = _owner_keys()

    assert await spend_log_api_keys_for_user(prisma, "alice", date(2000, 1, 1), date(2000, 1, 2)) == expected
