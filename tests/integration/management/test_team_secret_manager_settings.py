"""A team's ``secret_manager_settings`` credentials stay out of every team and organization response,
for the team's members, its keys and the proxy admin alike, while the stored row keeps them for the
proxy's own secret manager calls, where each masked value a save sends back keeps the stored credential.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Final

import httpx2 as httpx
import pytest
from pydantic import JsonValue

from tests.integration._support.client import (
    JSON_OBJECT,
    Scenario,
    object_value,
    string_value,
    team_admin_permissions,
)

ACCESS_KEY_ID: Final = f"integration-access-key-{uuid.uuid4().hex}"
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
    key: Final = (
        None
        if caller == "proxy_admin"
        else scenario.key(team_id=team.team_id, **({"user_id": team.member_id} if caller == "member" else {}))
    )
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


def _shown_settings(scenario: Scenario, team_id: str) -> dict[str, JsonValue]:
    read: Final = scenario.gateway.get("/team/info", {"team_id": team_id})
    return object_value(object_value(object_value(read["team_info"])["metadata"])["secret_manager_settings"])


def test_changing_one_setting_while_keeping_masked_credentials_keeps_the_stored_credentials(
    scenario: Scenario,
) -> None:
    team: Final = _team(scenario)

    saved: Final = scenario.gateway.request(
        "POST",
        "/team/update",
        {
            "team_id": team.team_id,
            "metadata": {
                "secret_manager_settings": {
                    **_shown_settings(scenario, team.team_id),
                    "aws_sts_endpoint": "https://sts.us-gov-west-1.amazonaws.com",
                }
            },
        },
    )

    _assert_hidden(saved)
    assert _stored_settings(scenario, team.team_id) == {
        **SETTINGS,
        "aws_sts_endpoint": "https://sts.us-gov-west-1.amazonaws.com",
    }


@pytest.mark.parametrize("sends_masked_credentials", [True, False])
def test_patching_the_settings_keeps_the_stored_credentials(scenario: Scenario, sends_masked_credentials: bool) -> None:
    team: Final = _team(scenario)
    shown: Final = _shown_settings(scenario, team.team_id) if sends_masked_credentials else {}

    patched: Final = scenario.gateway.request(
        "PATCH",
        f"/team/{team.team_id}",
        {"metadata": {"secret_manager_settings": {**shown, "aws_session_name": "integration-session"}}},
    )

    _assert_hidden(patched)
    assert _stored_settings(scenario, team.team_id) == {**SETTINGS, "aws_session_name": "integration-session"}


def test_a_new_team_with_a_masked_credential_is_refused(scenario: Scenario) -> None:
    alias: Final = f"integration-{uuid.uuid4().hex}"

    refused: Final = scenario.gateway.request(
        "POST",
        "/team/new",
        {
            "team_alias": alias,
            "secret_manager_settings": {"aws_secret_access_key": "***REDACTED***", "aws_region_name": "us-gov-west-1"},
        },
    )

    assert refused.status_code == 400, refused.text
    assert scenario.gateway.rows('SELECT team_id FROM "LiteLLM_TeamTable" WHERE team_alias = %s', (alias,)) == []


def test_a_team_admin_can_save_back_the_settings_but_not_change_them(scenario: Scenario) -> None:
    team: Final = _team(scenario)
    admin_key: Final = scenario.key(user_id=scenario.member(team.team_id, role="admin"), team_id=team.team_id)
    shown: Final = _shown_settings(scenario, team.team_id)

    with team_admin_permissions(scenario.gateway, ["metadata"]):
        saved_back: Final = scenario.gateway.request(
            "POST",
            "/team/update",
            {"team_id": team.team_id, "metadata": {"secret_manager_settings": shown, "team_purpose": "billing"}},
            key=admin_key,
        )
        changed: Final = scenario.gateway.request(
            "POST",
            "/team/update",
            {
                "team_id": team.team_id,
                "metadata": {"secret_manager_settings": {**shown, "aws_region_name": "us-gov-east-1"}},
            },
            key=admin_key,
        )

    _assert_hidden(saved_back)
    assert changed.status_code == 403, changed.text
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


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/team/block", {}),
        ("/team/unblock", {}),
        ("/team/permissions_update", {"team_member_permissions": ["/key/generate"]}),
        ("/team/member_delete", {"user_id": "member"}),
    ],
)
def test_team_writes_return_no_credentials(scenario: Scenario, path: str, body: dict[str, JsonValue]) -> None:
    team: Final = _team(scenario)
    member: Final = {"user_id": team.member_id} if body.get("user_id") == "member" else {}

    _assert_hidden(scenario.gateway.request("POST", path, {"team_id": team.team_id, **body, **member}))


@pytest.mark.parametrize("path", ["/team/model/add", "/team/model/delete"])
def test_team_model_writes_return_no_credentials(scenario: Scenario, path: str) -> None:
    team: Final = _team(scenario, models=["integration-model-a", "integration-model-b"])

    _assert_hidden(
        scenario.gateway.request("POST", path, {"team_id": team.team_id, "models": ["integration-model-b"]})
    )


@pytest.mark.parametrize("v2", [False, True])
def test_organization_updates_return_no_team_credentials(scenario: Scenario, v2: bool) -> None:
    organization_id: Final = scenario.organization()
    team: Final = _team(scenario, organization_id=organization_id)

    updated: Final = (
        scenario.gateway.request(
            "PATCH", f"/v2/organization/{organization_id}", {"metadata": {"purpose": "integration"}}
        )
        if v2
        else scenario.gateway.request(
            "PATCH", "/organization/update", {"organization_id": organization_id, "metadata": {"purpose": "integration"}}
        )
    )

    _assert_hidden(updated)
    assert team.team_id in updated.text
