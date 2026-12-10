import os
import uuid
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Final

import psycopg
import pytest
from psycopg import sql
from pydantic import JsonValue

from litellm.constants import SPEND_LOG_CLEANUP_JOB_NAME
from tests.integration._support.client import Gateway, eventually, list_value, object_value, string_value
from tests.integration._support.database import read_rows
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


def _every_rollup_holds(days: tuple[str, ...]) -> Mapping[str, tuple[str, ...]]:
    return {table: days for table in _REQUIRED_TEXT_COLUMNS}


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


def _listed_retention_value(gateway: Gateway) -> JsonValue:
    listed: Final = _SETTINGS.validate_json(
        gateway.request("GET", "/config/list", params={"config_type": "general_settings"}).content
    )
    return next((entry["field_value"] for entry in listed if entry["field_name"] == RETENTION_SETTING), "not listed")


def test_daily_spend_retention_alone_prunes_only_days_before_the_horizon_from_every_rollup(
    gateway: Gateway, tmp_path: Path
) -> None:
    marker: Final = f"integration-retention-{uuid.uuid4().hex}"
    expired, day_before_cutoff, on_the_cutoff, today = _day(200), _day(31), _day(30), _day(0)
    config: Final = _cleanup_config(tmp_path, {RETENTION_SETTING: "30d"})
    with owned_proxy(gateway, tmp_path, {}, config=config, state=OwnedState.PRIVATE) as owned:
        _seed_rollups(marker, (expired, day_before_cutoff, on_the_cutoff, today), database_url=owned.database_url)
        remaining: Final = eventually(
            lambda: _remaining_days(marker, database_url=owned.database_url),
            lambda days: not any(day_before_cutoff in kept or expired in kept for kept in days.values()),
            seconds=150,
        )
        assert remaining == _every_rollup_holds((on_the_cutoff, today)), remaining
        eventually(lambda: _succeeded_cleanup_runs(owned.database_url), lambda runs: runs > 0, seconds=30)


def test_config_update_turns_on_daily_spend_cleanup_without_a_restart(gateway: Gateway, tmp_path: Path) -> None:
    marker: Final = f"integration-retention-{uuid.uuid4().hex}"
    expired, on_the_cutoff, today = _day(200), _day(30), _day(0)
    config: Final = _cleanup_config(tmp_path, {})
    with (
        owned_proxy(gateway, tmp_path, {}, config=config, state=OwnedState.PRIVATE) as owned,
        owned.scenario() as scenario,
    ):
        model: Final = scenario.model()
        _seed_rollups(marker, (expired, on_the_cutoff, today), database_url=owned.database_url)
        assert _listed_retention_value(owned) is None
        owned.post("/config/update", {"general_settings": {RETENTION_SETTING: "30d"}})
        assert _listed_retention_value(owned) == "30d"
        remaining: Final = eventually(
            lambda: _remaining_days(marker, database_url=owned.database_url),
            lambda days: not any(expired in kept for kept in days.values()),
            seconds=150,
        )
        assert remaining == _every_rollup_holds((on_the_cutoff, today)), remaining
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
            assert _remaining_days(marker) == _every_rollup_holds((expired,))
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
            assert _remaining_days(marker) == _every_rollup_holds((expired,))
    finally:
        _delete_rollups(marker)


def test_owner_filtered_spend_logs_keep_a_deleted_keys_logs_after_its_daily_rows_are_pruned(
    gateway: Gateway, tmp_path: Path
) -> None:
    config: Final = _cleanup_config(tmp_path, {RETENTION_SETTING: "30d"})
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
        eventually(
            lambda: _owner_daily_api_keys(user_id, team_id, owned.database_url), lambda keys: not keys, seconds=150
        )

        window: Final = {"start_date": f"{_day(201)} 00:00:00", "end_date": f"{_day(199)} 23:59:59"}
        assert _listed_request_ids(owned, window, {"user_id": user_id}) == frozenset(request_ids)
        assert _listed_request_ids(owned, window, {"team_id": team_id}) == frozenset(request_ids)
        by_user: Final = owned.get(
            "/team/spend/by_user", {"team_ids": team_id, "start_date": _day(201), "end_date": _day(199)}
        )
        assert [
            (object_value(row)["user_id"], object_value(row)["api_requests"]) for row in list_value(by_user["results"])
        ] == [(user_id, 2)]
