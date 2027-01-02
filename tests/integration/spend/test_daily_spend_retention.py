import asyncio
import os
import uuid
from collections.abc import Iterator, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Final

import psycopg
import pytest
from psycopg import sql
from pydantic import JsonValue

from litellm.constants import PTU_SENTINEL_API_KEY, SPEND_LOG_CLEANUP_JOB_NAME
from litellm.proxy.db.db_transaction_queue.spend_log_cleanup import SpendLogCleanup
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.client import Gateway, eventually, list_value, object_value, string_value
from tests.integration._support.database import read_rows
from tests.integration._support.prisma_clients import connected_proxy_prisma
from tests.integration._support.process import OwnedState, owned_proxy
from tests.integration.spend.test_daily_tag_spend_retention import (
    _SETTINGS,
    _cleanup_config,
    _completion_id,
    _day,
    _seed_old_spend_log,
    _spend_log_present,
)

pytestmark: Final = pytest.mark.shares_worker_state

RETENTION_SETTING: Final = "maximum_daily_spend_retention_period"
_CUSTOMER_ROLLUP: Final = "LiteLLM_DailyEndUserSpend"
_REQUIRED_TEXT_COLUMNS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "LiteLLM_DailyUserSpend": ("api_key",),
        "LiteLLM_DailyTeamSpend": ("api_key",),
        "LiteLLM_DailyOrganizationSpend": ("api_key",),
        "LiteLLM_DailyEndUserSpend": ("api_key",),
        "LiteLLM_DailyAgentSpend": ("api_key",),
        "LiteLLM_DailyCustomerMemberSpend": ("customer_org_id",),
        "LiteLLM_DailyGlobalSpend": (),
    }
)


def _seed_rollups(marker: str, days: tuple[str, ...], *, database_url: str | None = None) -> None:
    with psycopg.connect(database_url or os.environ["DATABASE_URL"], autocommit=True) as connection:
        for table, required in _REQUIRED_TEXT_COLUMNS.items():
            columns = ("id", "date", "model", *required)
            insert = sql.SQL("INSERT INTO {} ({}, updated_at) VALUES ({}, now())").format(
                sql.Identifier(table),
                sql.SQL(", ").join(sql.Identifier(column) for column in columns),
                sql.SQL(", ").join(sql.Placeholder() for _ in columns),
            )
            for day in days:
                connection.execute(insert, (uuid.uuid4().hex, day, marker, *(marker for _ in required)))


def _delete_rollups(marker: str) -> None:
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as connection:
        for table in _REQUIRED_TEXT_COLUMNS:
            connection.execute(sql.SQL("DELETE FROM {} WHERE model = %s").format(sql.Identifier(table)), (marker,))


def _table_days(table: str, marker: str, database_url: str | None) -> tuple[str, ...]:
    rows: Final = read_rows(
        f'SELECT date FROM "{table}" WHERE model = %s ORDER BY date', (marker,), database_url=database_url
    )
    return tuple(str(row["date"]) for row in rows)


def _remaining_days(marker: str, *, database_url: str | None = None) -> Mapping[str, tuple[str, ...]]:
    return {table: _table_days(table, marker, database_url) for table in _REQUIRED_TEXT_COLUMNS}


def _pruned_rollups(days: Mapping[str, tuple[str, ...]]) -> tuple[tuple[str, ...], ...]:
    return tuple(kept for table, kept in days.items() if table != _CUSTOMER_ROLLUP)


def _rollups_hold(days: tuple[str, ...], *, customer: tuple[str, ...]) -> Mapping[str, tuple[str, ...]]:
    return {table: customer if table == _CUSTOMER_ROLLUP else days for table in _REQUIRED_TEXT_COLUMNS}


def _succeeded_cleanup_runs(database_url: str | None) -> int:
    rows: Final = read_rows(
        'SELECT count(*) AS runs FROM "LiteLLM_ScheduledJobRun" WHERE job_name = %s AND status::text = %s',
        (SPEND_LOG_CLEANUP_JOB_NAME, "SUCCEEDED"),
        database_url=database_url,
    )
    return int(str(rows[0]["runs"]))


def _owner_daily_api_keys(user_id: str, team_id: str, database_url: str | None) -> frozenset[tuple[str, str]]:
    rows: Final = read_rows(
        """SELECT 'user' AS owner, api_key FROM "LiteLLM_DailyUserSpend" WHERE user_id = %s
        UNION SELECT 'team' AS owner, api_key FROM "LiteLLM_DailyTeamSpend" WHERE team_id = %s""",
        (user_id, team_id),
        database_url=database_url,
    )
    return frozenset((str(row["owner"]), str(row["api_key"])) for row in rows)


def _backdate_owner_spend(
    request_ids: tuple[str, ...], user_id: str, team_id: str, day: str, days_ago: int, database_url: str | None
) -> None:
    with psycopg.connect(database_url or os.environ["DATABASE_URL"], autocommit=True) as connection:
        connection.execute(
            'UPDATE "LiteLLM_SpendLogs" SET "startTime" = "startTime" - make_interval(days => %s), '
            '"endTime" = "endTime" - make_interval(days => %s) WHERE request_id = ANY(%s)',
            (str(days_ago), str(days_ago), list(request_ids)),
        )
        connection.execute('UPDATE "LiteLLM_DailyUserSpend" SET date = %s WHERE user_id = %s', (day, user_id))
        connection.execute('UPDATE "LiteLLM_DailyTeamSpend" SET date = %s WHERE team_id = %s', (day, team_id))


def _listed_request_ids(gateway: Gateway, window: Mapping[str, str], owner: Mapping[str, str]) -> frozenset[JsonValue]:
    listed: Final = gateway.get("/spend/logs/v2", params={**window, **owner, "page_size": "100"})
    return frozenset(object_value(row)["request_id"] for row in list_value(listed["data"]))


def _requests_by_user(
    gateway: Gateway, team_id: str, start_day: str, end_day: str
) -> list[tuple[JsonValue, JsonValue]]:
    by_user: Final = gateway.get(
        "/team/spend/by_user", {"team_ids": team_id, "start_date": start_day, "end_date": end_day}
    )
    return [(object_value(row)["user_id"], object_value(row)["api_requests"]) for row in list_value(by_user["results"])]


def _await_cleanup_runs(database_url: str | None, runs: int) -> None:
    already: Final = _succeeded_cleanup_runs(database_url)
    eventually(lambda: _succeeded_cleanup_runs(database_url), lambda done: done >= already + runs, seconds=200)


def _listed_retention_value(gateway: Gateway) -> JsonValue:
    listed: Final = _SETTINGS.validate_json(
        gateway.request("GET", "/config/list", params={"config_type": "general_settings"}).content
    )
    return next((entry["field_value"] for entry in listed if entry["field_name"] == RETENTION_SETTING), "not listed")


@pytest.fixture(scope="module")
def retention_database() -> Iterator[str]:
    with migrated_database() as database_url:
        yield database_url


def _retention_boundary() -> str:
    rows: Final = read_rows(
        'SELECT param_value FROM "LiteLLM_Config" WHERE param_name = %s', ("daily_spend_rollups_pruned_before",)
    )
    return string_value(rows[0]["param_value"])


@pytest.mark.parametrize(
    "stored",
    [None, "null", '"broken"', '"yesterday"', '"2026-02-30"', '"99991231"', '"20000101"'],
    ids=("sql-null", "json-null", "text", "relative", "invalid-date", "compact-late", "compact-early"),
)
async def test_rollups_are_pruned_only_with_a_valid_persistent_boundary(
    stored: str | None, retention_database: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker: Final = f"integration-retention-{uuid.uuid4().hex}"
    seeded: Final = (_day(200), _day(0))
    monkeypatch.setenv("DATABASE_URL", retention_database)
    monkeypatch.delenv("DIRECT_URL", raising=False)
    monkeypatch.delenv("DATABASE_URL_READ_REPLICA", raising=False)
    _seed_rollups(marker, seeded)
    with psycopg.connect(retention_database, autocommit=True) as connection:
        connection.execute(
            'INSERT INTO "LiteLLM_Config" (param_name, param_value) VALUES (%s, %s::jsonb) '
            "ON CONFLICT (param_name) DO UPDATE SET param_value = EXCLUDED.param_value",
            ("daily_spend_rollups_pruned_before", stored),
        )
    async with connected_proxy_prisma() as prisma:
        earliest: Final = _day(30)
        outcome: Final = await SpendLogCleanup({RETENTION_SETTING: "30d"}).cleanup_old_spend_logs(prisma)
        if stored not in (None, "null"):
            assert outcome == "aborted"
            assert _remaining_days(marker) == _rollups_hold(seeded, customer=seeded)
            return

        assert outcome == "completed"
        assert _remaining_days(marker) == _rollups_hold((seeded[1],), customer=seeded)
        recorded: Final = _retention_boundary()
        assert earliest <= recorded <= _day(30)
        assert await SpendLogCleanup({RETENTION_SETTING: "90d"}).cleanup_old_spend_logs(prisma) == "completed"
        assert _retention_boundary() == recorded


def test_daily_spend_retention_alone_prunes_days_before_the_horizon_from_every_rollup_but_the_customer_one(
    gateway: Gateway, tmp_path: Path
) -> None:
    marker: Final = f"integration-retention-{uuid.uuid4().hex}"
    seeded: Final = (_day(200), _day(31), _day(30), _day(0))
    expired, day_before_cutoff, on_the_cutoff, today = seeded
    config: Final = _cleanup_config(tmp_path, {RETENTION_SETTING: "30d"})
    with owned_proxy(gateway, tmp_path, {}, config=config, state=OwnedState.PRIVATE) as owned:
        _seed_rollups(marker, seeded, database_url=owned.database_url)
        eventually(
            lambda: _remaining_days(marker, database_url=owned.database_url),
            lambda days: not any(day_before_cutoff in kept or expired in kept for kept in _pruned_rollups(days)),
            seconds=150,
        )
        _await_cleanup_runs(owned.database_url, 1)
        remaining: Final = _remaining_days(marker, database_url=owned.database_url)
        assert remaining == _rollups_hold((on_the_cutoff, today), customer=seeded), remaining


def test_config_update_turns_on_daily_spend_cleanup_without_a_restart(gateway: Gateway, tmp_path: Path) -> None:
    marker: Final = f"integration-retention-{uuid.uuid4().hex}"
    seeded: Final = (_day(200), _day(30), _day(0))
    expired, on_the_cutoff, today = seeded
    config: Final = _cleanup_config(tmp_path, {})
    with (
        owned_proxy(gateway, tmp_path, {}, config=config, state=OwnedState.PRIVATE) as owned,
        owned.scenario() as scenario,
    ):
        model: Final = scenario.model()
        _seed_rollups(marker, seeded, database_url=owned.database_url)
        assert _listed_retention_value(owned) is None
        owned.post("/config/update", {"general_settings": {RETENTION_SETTING: "30d"}})
        assert _listed_retention_value(owned) == "30d"
        remaining: Final = eventually(
            lambda: _remaining_days(marker, database_url=owned.database_url),
            lambda days: not any(expired in kept for kept in _pruned_rollups(days)),
            seconds=150,
        )
        assert remaining == _rollups_hold((on_the_cutoff, today), customer=seeded), remaining
        assert _completion_id(owned, model).startswith("chatcmpl-")


def test_unparseable_daily_spend_retention_deletes_nothing_and_keeps_serving(gateway: Gateway, tmp_path: Path) -> None:
    marker: Final = f"integration-retention-{uuid.uuid4().hex}"
    request_id: Final = f"integration-retention-{uuid.uuid4().hex}"
    expired: Final = _day(200)
    _seed_rollups(marker, (expired,))
    _seed_old_spend_log(request_id, days_ago=200)
    try:
        config: Final = _cleanup_config(
            tmp_path, {RETENTION_SETTING: "soon", "maximum_spend_logs_retention_period": "30d"}
        )
        with owned_proxy(gateway, tmp_path, {}, config=config) as owned, owned.scenario() as scenario:
            model: Final = scenario.model()
            eventually(lambda: _spend_log_present(request_id), lambda present: not present, seconds=150)
            assert _remaining_days(marker) == _rollups_hold((expired,), customer=(expired,))
            assert _completion_id(owned, model).startswith("chatcmpl-")
    finally:
        _delete_rollups(marker)


def test_daily_spend_rollups_are_kept_forever_when_their_retention_is_unset(gateway: Gateway, tmp_path: Path) -> None:
    marker: Final = f"integration-retention-{uuid.uuid4().hex}"
    request_id: Final = f"integration-retention-{uuid.uuid4().hex}"
    expired: Final = _day(200)
    _seed_rollups(marker, (expired,))
    _seed_old_spend_log(request_id, days_ago=200)
    try:
        config: Final = _cleanup_config(tmp_path, {"maximum_spend_logs_retention_period": "30d"})
        with owned_proxy(gateway, tmp_path, {}, config=config):
            eventually(lambda: _spend_log_present(request_id), lambda present: not present, seconds=150)
            assert _remaining_days(marker) == _rollups_hold((expired,), customer=(expired,))
    finally:
        _delete_rollups(marker)


def test_owner_filtered_spend_logs_keep_a_deleted_keys_logs_once_its_daily_rows_are_pruned_whatever_the_period_is_now(
    gateway: Gateway, tmp_path: Path
) -> None:
    config: Final = _cleanup_config(tmp_path, {"maximum_daily_tag_spend_retention_period": "30d"})
    with (
        owned_proxy(gateway, tmp_path, {}, config=config, state=OwnedState.PRIVATE) as owned,
        owned.scenario() as scenario,
    ):
        model: Final = scenario.model()
        team_id: Final = scenario.team(models=[model])
        user_id: Final = scenario.member(team_id)
        live_key: Final = scenario.key(user_id=user_id, team_id=team_id, models=[model])
        deleted_key: Final = string_value(
            owned.post("/key/generate", {"user_id": user_id, "team_id": team_id, "models": [model]})["key"]
        )
        request_ids: Final = tuple(
            string_value(owned.chat(model, key=key, text=f"retention scope {uuid.uuid4().hex}")["id"])
            for key in (deleted_key, live_key)
        )
        eventually(
            lambda: read_rows(
                'SELECT request_id FROM "LiteLLM_SpendLogs" WHERE request_id = ANY(%s)',
                (list(request_ids),),
                database_url=owned.database_url,
            ),
            lambda rows: len(rows) == 2,
            seconds=70,
        )
        eventually(
            lambda: _owner_daily_api_keys(user_id, team_id, owned.database_url),
            lambda keys: len(keys) == 4,
            seconds=70,
        )
        owned.post("/key/delete", {"keys": [deleted_key]})
        _backdate_owner_spend(request_ids, user_id, team_id, _day(200), 200, owned.database_url)
        window: Final = {"start_date": f"{_day(201)} 00:00:00", "end_date": f"{_day(199)} 23:59:59"}

        def listed_by_each_owner_filter() -> tuple[
            frozenset[JsonValue], frozenset[JsonValue], list[tuple[JsonValue, JsonValue]]
        ]:
            return (
                _listed_request_ids(owned, window, {"user_id": user_id}),
                _listed_request_ids(owned, window, {"team_id": team_id}),
                _requests_by_user(owned, team_id, _day(201), _day(199)),
            )

        both_requests: Final = (frozenset(request_ids), frozenset(request_ids), [(user_id, 2)])

        owned.post("/config/update", {"general_settings": {RETENTION_SETTING: "30d"}})
        eventually(
            lambda: _owner_daily_api_keys(user_id, team_id, owned.database_url), lambda keys: not keys, seconds=150
        )
        assert listed_by_each_owner_filter() == both_requests

        owned.post("/config/update", {"general_settings": {RETENTION_SETTING: "400d"}})
        assert _listed_retention_value(owned) == "400d"
        _await_cleanup_runs(owned.database_url, 2)
        assert listed_by_each_owner_filter() == both_requests, "the period was raised after the rows were pruned"

        owned.post("/config/field/delete", {"field_name": RETENTION_SETTING, "config_type": "general_settings"})
        assert _listed_retention_value(owned) is None
        _await_cleanup_runs(owned.database_url, 2)
        assert listed_by_each_owner_filter() == both_requests, "the period was unset after the rows were pruned"


async def _ptu_rows_written_by_catch_up(database_url: str) -> int:
    from litellm.proxy.spend_tracking.ptu_flat_cost_rollup import run_ptu_flat_cost_backfill

    async with connected_proxy_prisma(database_url) as prisma:
        return (await run_ptu_flat_cost_backfill(prisma)).rows_written


def _ptu_priced_days(model_id: str, database_url: str | None) -> tuple[str, ...]:
    rows: Final = read_rows(
        'SELECT date FROM "LiteLLM_DailyTeamSpend" WHERE api_key = %s AND model = %s ORDER BY date',
        (PTU_SENTINEL_API_KEY, model_id),
        database_url=database_url,
    )
    return tuple(str(row["date"]) for row in rows)


def _seed_late_request_row(team_id: str, day: str, database_url: str | None) -> None:
    with psycopg.connect(database_url or os.environ["DATABASE_URL"], autocommit=True) as connection:
        connection.execute(
            'INSERT INTO "LiteLLM_DailyTeamSpend" (id, team_id, date, api_key, model, spend, updated_at) '
            "VALUES (%s, %s, %s, %s, %s, 1.0, now())",
            (uuid.uuid4().hex, team_id, day, f"integration-late-{uuid.uuid4().hex}", "gpt-4.1"),
        )


def test_ptu_catch_up_never_prices_a_pruned_day_again_even_once_a_late_request_row_lands_on_it(
    gateway: Gateway, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config: Final = _cleanup_config(tmp_path, {})
    with owned_proxy(
        gateway, tmp_path, {"LITELLM_ENABLE_PTU_COST_ATTRIBUTION": "True"}, config=config, state=OwnedState.PRIVATE
    ) as owned:
        database_url: Final = string_value(owned.database_url)
        monkeypatch.setenv("DATABASE_URL", database_url)
        monkeypatch.delenv("DIRECT_URL", raising=False)
        monkeypatch.delenv("DATABASE_URL_READ_REPLICA", raising=False)
        team: Final = owned.post("/team/new", {"team_alias": f"integration-{uuid.uuid4().hex}"})
        team_id: Final = string_value(team["team_id"])
        created: Final = owned.post(
            "/model/new",
            {
                "model_name": f"integration-ptu-{uuid.uuid4().hex}",
                "litellm_params": {
                    "model": "azure/integration-ptu",
                    "api_base": "http://127.0.0.1:9",
                    "api_key": "integration-provider-key",
                    "api_version": "2025-03-01-preview",
                },
                "model_info": {
                    "base_model": "azure/gpt-4.1",
                    "ptu_count": 1,
                    "cost_per_ptu_per_hour": 2.0,
                    "ptu_effective_from": f"{_day(60)}T00:00:00Z",
                    "ptu_shares": {team_id: 1},
                },
            },
        )
        model_id: Final = string_value(object_value(created["model_info"])["id"])
        assert asyncio.run(_ptu_rows_written_by_catch_up(database_url)) == 60
        assert _ptu_priced_days(model_id, database_url) == tuple(_day(ago) for ago in range(60, 0, -1))

        owned.post("/config/update", {"general_settings": {RETENTION_SETTING: "30d"}})
        kept: Final = tuple(_day(ago) for ago in range(30, 0, -1))
        eventually(lambda: _ptu_priced_days(model_id, database_url), lambda days: days == kept, seconds=150)

        _seed_late_request_row(team_id, _day(45), database_url)
        assert asyncio.run(_ptu_rows_written_by_catch_up(database_url)) == 0
        assert _ptu_priced_days(model_id, database_url) == kept
