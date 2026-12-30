"""GET /audit lists the rows that team, key and deployment warning updates wrote, with the stored before and after state."""

import os
from hashlib import sha256
from itertools import chain
from pathlib import Path
from typing import Final
from uuid import uuid4

import httpx
import pytest
from tests.integration._support.client import Gateway, eventually, list_value, object_value
from tests.integration._support.database import read_rows, write_rows
from tests.integration._support.process import graceful_stop_seconds, owned_proxy_process, stop_root_process
from pydantic import JsonValue

OWNED_PROXY_TIMEOUT: Final = int(2 * graceful_stop_seconds() + 120)
UPDATED_ROWS_SQL: Final = """SELECT id FROM "LiteLLM_AuditLog" WHERE object_id = %s AND action = 'updated'"""
STORE_BEFORE_VALUE_AS_JSON_TEXT_SQL: Final = """UPDATE "LiteLLM_AuditLog" SET before_value = to_jsonb(before_value::text)
WHERE object_id = %s AND action = 'updated'"""


WARNING_ID: Final = "env_credential_login"
WARNING_IGNORES_OBJECT_ID: Final = "deployment_warning_ignores"
WARNING_IGNORE_ROWS_SQL: Final = """SELECT id FROM "LiteLLM_AuditLog" WHERE object_id = %s ORDER BY updated_at"""
TIED_ROWS_SQL: Final = """INSERT INTO "LiteLLM_AuditLog" (id, updated_at, changed_by, action, table_name, object_id)
SELECT row_id, timestamp '2030-01-01', %s, 'updated', 'LiteLLM_UserTable', row_id
FROM unnest(string_to_array(%s, ',')) AS row_id"""


def _audit_page(candidate: Gateway, object_id: str) -> httpx.Response:
    eventually(lambda: read_rows(UPDATED_ROWS_SQL, (object_id,)), lambda rows: len(rows) == 1, seconds=30)
    return candidate.request("GET", "/audit", params={"object_id": object_id})


def _before_values_of_updates(page: httpx.Response) -> list[JsonValue]:
    logs: Final = (object_value(log) for log in list_value(object_value(page.json())["audit_logs"]))
    return [log["before_value"] for log in logs if log["action"] == "updated"]


@pytest.mark.timeout(OWNED_PROXY_TIMEOUT)
def test_the_audit_page_lists_a_team_update_and_a_key_update_with_the_state_before_as_an_object(
    gateway: Gateway, tmp_path: Path
) -> None:
    assert os.environ.get("LITELLM_LICENSE"), "LITELLM_LICENSE must be set: audit logs are an enterprise feature"
    with (
        owned_proxy_process(
            gateway,
            tmp_path,
            {"DATABASE_URL": os.environ["DATABASE_URL"], "LITELLM_STORE_AUDIT_LOGS": "true"},
            remove_environment=("DATABASE_URL_READ_REPLICA",),
        ) as owned,
        owned.gateway.scenario() as scenario,
    ):
        candidate: Final = owned.gateway
        team: Final = scenario.team()
        token: Final = sha256(scenario.key().encode()).hexdigest()
        candidate.post("/team/update", {"team_id": team, "max_budget": 7})
        candidate.post("/key/update", {"key": token, "max_budget": 3})

        team_page: Final = _audit_page(candidate, team)
        key_page: Final = _audit_page(candidate, token)

        assert (team_page.status_code, key_page.status_code) == (200, 200), f"{team_page.text} {key_page.text}"
        team_before: Final = [object_value(value) for value in _before_values_of_updates(team_page)]
        key_before: Final = [object_value(value) for value in _before_values_of_updates(key_page)]
        assert [before["team_id"] for before in team_before] == [team], team_page.text
        assert [before["token"] for before in key_before] == [token], key_page.text


@pytest.mark.timeout(OWNED_PROXY_TIMEOUT)
def test_the_audit_page_lists_an_update_row_whose_state_before_was_stored_as_json_text(
    gateway: Gateway, tmp_path: Path
) -> None:
    assert os.environ.get("LITELLM_LICENSE"), "LITELLM_LICENSE must be set: audit logs are an enterprise feature"
    with (
        owned_proxy_process(
            gateway,
            tmp_path,
            {"DATABASE_URL": os.environ["DATABASE_URL"], "LITELLM_STORE_AUDIT_LOGS": "true"},
            remove_environment=("DATABASE_URL_READ_REPLICA",),
        ) as owned,
        owned.gateway.scenario() as scenario,
    ):
        candidate: Final = owned.gateway
        team: Final = scenario.team()
        candidate.post("/team/update", {"team_id": team, "max_budget": 7})
        stored: Final = _audit_page(candidate, team)
        write_rows(STORE_BEFORE_VALUE_AS_JSON_TEXT_SQL, (team,))

        page: Final = candidate.request("GET", "/audit", params={"object_id": team})
        row_id: Final = read_rows(UPDATED_ROWS_SQL, (team,))[0]["id"]
        by_id: Final = candidate.request("GET", f"/audit/{row_id}")

        assert (page.status_code, by_id.status_code) == (200, 200), f"{page.text} {by_id.text}"
        assert _before_values_of_updates(page) == _before_values_of_updates(stored), page.text
        assert object_value(by_id.json())["before_value"] == _before_values_of_updates(stored)[0], by_id.text


def _warning_ignore_row_ids(candidate: Gateway, count: int) -> list[JsonValue]:
    rows: Final = eventually(
        lambda: candidate.rows(WARNING_IGNORE_ROWS_SQL, (WARNING_IGNORES_OBJECT_ID,)),
        lambda found: len(found) == count,
        seconds=30,
    )
    return [row["id"] for row in rows]


def _warning_ids(entries: JsonValue) -> list[JsonValue]:
    return [object_value(entry)["id"] for entry in list_value(entries)]


def _warning_was_ignored(log: dict[str, JsonValue]) -> tuple[bool, bool]:
    return (WARNING_ID in _warning_ids(log["before_value"]), WARNING_ID in _warning_ids(log["updated_values"]))


@pytest.mark.timeout(OWNED_PROXY_TIMEOUT)
def test_the_audit_page_lists_the_rows_written_by_snoozing_and_restoring_a_deployment_warning(
    gateway: Gateway, tmp_path: Path
) -> None:
    assert os.environ.get("LITELLM_LICENSE"), "LITELLM_LICENSE must be set: audit logs are an enterprise feature"
    with owned_proxy_process(gateway, tmp_path, {"LITELLM_STORE_AUDIT_LOGS": "true"}) as owned:
        candidate: Final = owned.gateway
        assert candidate.database_url, "the proxy must own a private database: the warning ignores are instance-wide"
        warning_path: Final = f"/health/deployment_warnings/{WARNING_ID}"
        try:
            snoozed: Final = candidate.request("PATCH", warning_path, {"ignored": True, "snooze_seconds": 604800})
            assert snoozed.status_code == 200, snoozed.text
            snooze_row_id: Final = _warning_ignore_row_ids(candidate, 1)[-1]
        finally:
            restored: Final = candidate.request("PATCH", warning_path, {"ignored": False})
        assert restored.status_code == 200, restored.text
        restore_row_id: Final = _warning_ignore_row_ids(candidate, 2)[-1]

        unfiltered: Final = candidate.request("GET", "/audit", params={"page": "1", "page_size": "100"})
        assert unfiltered.status_code == 200, unfiltered.text
        snooze_row: Final = candidate.request("GET", f"/audit/{snooze_row_id}")
        assert snooze_row.status_code == 200, snooze_row.text
        restore_row: Final = candidate.request("GET", f"/audit/{restore_row_id}")
        assert restore_row.status_code == 200, restore_row.text

        listed: Final = {
            log["id"]: _warning_was_ignored(log)
            for log in (object_value(log) for log in list_value(object_value(unfiltered.json())["audit_logs"]))
            if log["id"] in (snooze_row_id, restore_row_id)
        }
        assert listed == {snooze_row_id: (False, True), restore_row_id: (True, False)}, unfiltered.text
        assert _warning_was_ignored(object_value(snooze_row.json())) == (False, True), snooze_row.text
        assert _warning_was_ignored(object_value(restore_row.json())) == (True, False), restore_row.text


def test_the_audit_pages_list_rows_that_share_a_time_once_each_in_id_order(gateway: Gateway) -> None:
    assert os.environ.get("LITELLM_LICENSE"), "LITELLM_LICENSE must be set: audit logs are an enterprise feature"
    changed_by: Final = f"audit-tie-{uuid4().hex}"
    ids: Final = tuple(f"{changed_by}-{index}" for index in (4, 2, 5, 1, 3, 0))
    write_rows(TIED_ROWS_SQL, (changed_by, ",".join(ids)))

    pages: Final = tuple(
        gateway.request("GET", "/audit", params={"changed_by": changed_by, "page_size": "2", "page": str(page)})
        for page in (1, 2, 3)
    )

    assert all(page.status_code == 200 for page in pages), [page.text for page in pages]
    logs: Final = chain.from_iterable(list_value(object_value(page.json())["audit_logs"]) for page in pages)
    assert tuple(object_value(log)["id"] for log in logs) == tuple(sorted(ids))


def _user_update_entries(candidate: Gateway, user_id: str) -> int:
    page: Final = candidate.request(
        "GET",
        "/audit",
        params={"table_name": "LiteLLM_UserTable", "action": "updated", "object_id": user_id, "page_size": "100"},
    )
    return len(list_value(object_value(page.json())["audit_logs"]))


@pytest.mark.timeout(OWNED_PROXY_TIMEOUT)
def test_an_all_users_bulk_update_lists_each_changed_user_once_and_nothing_for_a_resend(
    gateway: Gateway, tmp_path: Path
) -> None:
    assert os.environ.get("LITELLM_LICENSE"), "LITELLM_LICENSE must be set: audit logs are an enterprise feature"
    with owned_proxy_process(gateway, tmp_path, {"LITELLM_STORE_AUDIT_LOGS": "true"}) as owned:
        candidate: Final = owned.gateway
        with candidate.scenario() as scenario:
            users: Final = (scenario.user(metadata={"team": "infra", "on": 1}), scenario.user(max_budget=9))
            update: Final = {
                "all_users": True,
                "user_updates": {
                    "metadata": {"team": "ml", "on": True},
                    "budget_limits": [{"budget_duration": "1d", "max_budget": 5}],
                    "max_budget": None,
                },
            }

            candidate.post("/user/bulk_update", update)
            eventually(
                lambda: tuple(_user_update_entries(candidate, user) for user in users),
                lambda counts: counts == (1, 1),
                seconds=30,
            )
            candidate.post("/user/bulk_update", update)
            candidate.post("/user/update", {"user_id": users[0], "max_budget": 3})
            eventually(lambda: _user_update_entries(candidate, users[0]), lambda count: count == 2, seconds=30)

        assert stop_root_process(owned.process), "the proxy must stop gracefully so its audit writes finish"
        assert tuple(len(candidate.rows(UPDATED_ROWS_SQL, (user,))) for user in users) == (2, 1)

