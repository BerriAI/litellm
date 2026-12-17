from datetime import datetime, timedelta, timezone
from typing import Final

import pytest
from pydantic import JsonValue

from tests.integration._support.client import Scenario, string_value


@pytest.mark.parametrize(
    ("fields", "expected_days"),
    [
        pytest.param({"duration": "1d"}, 1, id="shorter"),
        pytest.param({}, 30, id="omitted"),
        pytest.param({"duration": None}, 30, id="null"),
    ],
)
def test_generate_team_member_key_duration(
    scenario: Scenario, fields: dict[str, JsonValue], expected_days: int
) -> None:
    team: Final = scenario.team(team_member_key_duration="30d")
    member: Final = scenario.member(team)
    requested_at: Final = datetime.now(timezone.utc)

    key: Final = scenario.gateway.post("/key/generate", {"team_id": team, "user_id": member, **fields})
    scenario.cleanups.callback(scenario.delete_key, string_value(key["key"]))

    expires: Final = datetime.fromisoformat(string_value(key["expires"]))
    assert (
        requested_at + timedelta(days=expected_days)
        <= expires
        <= datetime.now(timezone.utc) + timedelta(days=expected_days)
    )


def test_clearing_the_team_member_key_duration_stops_limiting_member_keys(scenario: Scenario) -> None:
    team: Final = scenario.team(team_member_key_duration="30d")
    member: Final = scenario.member(team)

    scenario.gateway.post("/team/update", {"team_id": team, "team_member_key_duration": ""})
    key: Final = scenario.gateway.post("/key/generate", {"team_id": team, "user_id": member})
    scenario.cleanups.callback(scenario.delete_key, string_value(key["key"]))

    assert key["expires"] is None
