import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Final

import httpx
import psycopg
import pytest
from pydantic import JsonValue

from tests.integration._support.client import Gateway, eventually, object_value
from tests.integration._support.database import read_rows


def _status_codes_of_edits_that_all_read_before_any_write(
    team_id: str, edits: Sequence[Callable[[], httpx.Response]]
) -> list[int]:
    blocked: Final = (
        "SELECT pid::text AS pid FROM pg_stat_activity"
        " WHERE datname = current_database() AND cardinality(pg_blocking_pids(pid)) > 0"
    )
    with ThreadPoolExecutor(len(edits)) as pool:
        with psycopg.connect(os.environ["DATABASE_URL"]) as holder:
            holder.execute('SELECT 1 FROM "LiteLLM_TeamTable" WHERE team_id = %s FOR UPDATE', (team_id,))
            pending: Final = [pool.submit(edit) for edit in edits]
            eventually(lambda: read_rows(blocked, ()), lambda rows: len(rows) >= len(edits), seconds=10)
        return [response.result().status_code for response in pending]


def _stored_metadata(team_id: str) -> dict[str, JsonValue]:
    rows: Final = read_rows('SELECT metadata FROM "LiteLLM_TeamTable" WHERE team_id = %s', (team_id,))
    return object_value(rows[0]["metadata"])


def test_concurrent_team_updates_keep_every_change(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        team_id: Final = scenario.team(metadata={"retained": "value"})
        update: Final = partial(gateway.request, "POST", "/team/update")
        statuses: Final = _status_codes_of_edits_that_all_read_before_any_write(
            team_id,
            [
                partial(update, {"team_id": team_id, "model_rpm_limit": {"cheap": 7}}),
                partial(update, {"team_id": team_id, "model_tpm_limit": {"cheap": 8}}),
            ],
        )
        assert statuses == [200, 200]
        assert _stored_metadata(team_id) == {
            "retained": "value",
            "model_rpm_limit": {"cheap": 7},
            "model_tpm_limit": {"cheap": 8},
        }


def _callback(team_id: str, name: str, variables: dict[str, JsonValue]) -> tuple[str, str, dict[str, JsonValue]]:
    body: Final[dict[str, JsonValue]] = {
        "callback_name": name,
        "callback_type": "success",
        "callback_vars": variables,
    }
    return "POST", f"/team/{team_id}/callback", body


def _langfuse(team_id: str) -> tuple[str, str, dict[str, JsonValue]]:
    return _callback(team_id, "langfuse", {"langfuse_public_key": "public", "langfuse_secret_key": "private"})


def _langsmith(team_id: str) -> tuple[str, str, dict[str, JsonValue]]:
    return _callback(team_id, "langsmith", {"langsmith_api_key": "private"})


def _metadata_patch(team_id: str) -> tuple[str, str, dict[str, JsonValue]]:
    return "PATCH", f"/team/{team_id}", {"metadata": {"owner": "after", "dropped": None}}


@pytest.mark.parametrize(
    ("other_edit", "callbacks", "metadata"),
    [
        (_langsmith, {"langfuse", "langsmith"}, {"owner": "before", "dropped": True}),
        (_metadata_patch, {"langfuse"}, {"owner": "after"}),
    ],
)
def test_a_callback_added_during_another_team_edit_is_kept_with_that_edit(
    gateway: Gateway,
    other_edit: Callable[[str], tuple[str, str, dict[str, JsonValue]]],
    callbacks: set[str],
    metadata: dict[str, JsonValue],
) -> None:
    with gateway.scenario() as scenario:
        team_id: Final = scenario.team(metadata={"owner": "before", "dropped": True})
        statuses: Final = _status_codes_of_edits_that_all_read_before_any_write(
            team_id, [partial(gateway.request, *edit(team_id)) for edit in (_langfuse, other_edit)]
        )
        assert statuses == [200, 200]
        stored: Final = _stored_metadata(team_id)
        logging: Final = stored["logging"]
        assert isinstance(logging, list)
        assert {object_value(entry)["callback_name"] for entry in logging} == callbacks
        assert {key: value for key, value in stored.items() if key != "logging"} == metadata
