"""A team's ``secret_manager_settings`` credentials stay out of every team and organization response,
for the team's members, its keys and the proxy admin alike, while the stored row keeps them for the
proxy's own secret manager calls, including after a client saves back the masked settings it read,
and a save that changes the settings but keeps a masked credential is refused.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Final

import httpx
import pytest
from pydantic import JsonValue

from tests.integration._support.client import JSON_OBJECT, Scenario, object_value, string_value

ACCESS_KEY_ID: Final = "AKIAINTEGRATION00000"
SECRET_ACCESS_KEY: Final = f"integration-secret-{uuid.uuid4().hex}"
SETTINGS: Final[dict[str, JsonValue]] = {
    "aws_access_key_id": ACCESS_KEY_ID,
    "aws_secret_access_key": SECRET_ACCESS_KEY,
    "aws_region_name": "us-gov-west-1",
}


@dataclass(frozen=True, slots=True)
class _Team:
    team_id: str
    member_id: str
    created: httpx.Response
    member_added: httpx.Response
    member_key: str
    team_key: str


def _team(scenario: Scenario, **fields: JsonValue) -> _Team:
    created: Final = scenario.gateway.request(
        "POST",
        "/team/new",
        {"team_alias": f"integration-{uuid.uuid4().hex}", "secret_manager_settings": SETTINGS, **fields},
    )
    assert created.status_code == 200, created.text
    team_id: Final = string_value(JSON_OBJECT.validate_json(created.content)["team_id"])
    scenario.cleanups.callback(scenario.delete_team, team_id)
    member_id: Final = scenario.user(user_role="internal_user")
    member_added: Final = scenario.gateway.request(
        "POST", "/team/member_add", {"team_id": team_id, "member": {"role": "user", "user_id": member_id}}
    )
    assert member_added.status_code == 200, member_added.text
    return _Team(
        team_id=team_id,
        member_id=member_id,
        created=created,
        member_added=member_added,
        member_key=scenario.key(user_id=member_id, team_id=team_id),
        team_key=scenario.key(team_id=team_id),
    )


def _stored_settings(scenario: Scenario, team_id: str) -> JsonValue:
    rows: Final = scenario.gateway.rows('SELECT metadata FROM "LiteLLM_TeamTable" WHERE team_id = %s', (team_id,))
    return object_value(rows[0]["metadata"])["secret_manager_settings"]


def _assert_hidden(response: httpx.Response) -> None:
    assert response.status_code == 200, response.text
    assert SECRET_ACCESS_KEY not in response.text
    assert ACCESS_KEY_ID not in response.text
    assert "us-gov-west-1" in response.text


def test_creating_a_team_and_adding_a_member_return_no_credentials(scenario: Scenario) -> None:
    team: Final = _team(scenario)

    _assert_hidden(team.created)
    _assert_hidden(team.member_added)
    assert _stored_settings(scenario, team.team_id) == SETTINGS


@pytest.mark.parametrize(
    ("path", "caller"),
    [
        ("/team/info", "proxy_admin"),
        ("/team/info", "member"),
        ("/team/info", "team_key"),
        ("/team/list", "proxy_admin"),
        ("/team/list", "member"),
        ("/v2/team/list", "proxy_admin"),
        ("/v2/team/list", "member"),
    ],
)
def test_team_reads_return_no_credentials_to_any_caller(scenario: Scenario, path: str, caller: str) -> None:
    team: Final = _team(scenario)
    key: Final = {"proxy_admin": None, "member": team.member_key, "team_key": team.team_key}[caller]
    params: Final = {"team_id": team.team_id} if path == "/team/info" else {"user_id": team.member_id}

    response: Final = scenario.gateway.request("GET", path, key=key, params=params)

    _assert_hidden(response)
    assert team.team_id in response.text


def test_saving_back_the_settings_a_read_returned_keeps_the_stored_credentials(scenario: Scenario) -> None:
    team: Final = _team(scenario)
    read: Final = scenario.gateway.get("/team/info", {"team_id": team.team_id})
    shown_metadata: Final = object_value(object_value(read["team_info"])["metadata"])

    saved: Final = scenario.gateway.request(
        "POST", "/team/update", {"team_id": team.team_id, "metadata": {**shown_metadata, "team_purpose": "billing"}}
    )

    _assert_hidden(saved)
    assert _stored_settings(scenario, team.team_id) == SETTINGS


def test_changing_the_settings_while_keeping_masked_credentials_is_refused(scenario: Scenario) -> None:
    team: Final = _team(scenario)
    read: Final = scenario.gateway.get("/team/info", {"team_id": team.team_id})
    shown_metadata: Final = object_value(object_value(read["team_info"])["metadata"])
    shown_settings: Final = object_value(shown_metadata["secret_manager_settings"])

    refused: Final = scenario.gateway.request(
        "POST",
        "/team/update",
        {
            "team_id": team.team_id,
            "metadata": {
                **shown_metadata,
                "secret_manager_settings": {**shown_settings, "aws_sts_endpoint": "https://sts.example.test"},
            },
        },
    )

    assert refused.status_code == 400, refused.text
    assert _stored_settings(scenario, team.team_id) == SETTINGS


def test_organization_reads_return_no_team_credentials(scenario: Scenario) -> None:
    organization_id: Final = scenario.organization()
    team: Final = _team(scenario, organization_id=organization_id)
    org_member_key: Final = scenario.key(user_id=scenario.org_member(organization_id, "internal_user"))

    listed: Final = scenario.gateway.request("GET", "/organization/list", key=org_member_key)
    info: Final = scenario.gateway.request("GET", "/organization/info", params={"organization_id": organization_id})

    _assert_hidden(listed)
    _assert_hidden(info)
    assert team.team_id in listed.text
