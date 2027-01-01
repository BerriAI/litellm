import os
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import httpx
import pytest
import yaml
from pydantic import JsonValue

from tests.integration._support.client import Gateway, gateway_from_environment, object_value, string_value
from tests.integration._support.database import read_rows
from tests.integration._support.mcp import mcp_peer
from tests.integration._support.process import OwnedState, owned_proxy

ORGANIZATION_CALLS: Final = ("/team/new", "/team/update", "/key/generate", "/key/update")
DEFAULT_CONFIG: Final = Path(__file__).resolve().parents[1] / "proxy_config.yaml"
ALLOWED_SERVER: Final = "allowed-server"
OTHER_SERVER: Final = "other-server"


@pytest.fixture(scope="module")
def lagging(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    """A proxy whose read replica is another database, so nothing it writes ever reaches the replica."""
    directory: Final = tmp_path_factory.mktemp("lagging")
    config: Final = directory / "config.yaml"
    with mcp_peer() as peer, gateway_from_environment() as shared:
        servers: Final = {
            identity.replace("-", "_"): {**peer.registration(), "server_id": identity}
            for identity in (ALLOWED_SERVER, OTHER_SERVER)
        }
        config.write_text(DEFAULT_CONFIG.read_text() + "\n" + yaml.safe_dump({"mcp_servers": servers}))
        with owned_proxy(
            shared,
            directory,
            {"DATABASE_URL_READ_REPLICA": os.environ["DATABASE_URL"]},
            config=config,
            state=OwnedState.PRIVATE,
        ) as proxy:
            assert proxy.database_url is not None and proxy.database_url != os.environ["DATABASE_URL"]
            yield proxy


def _body(path: str, organization: str, team: str, key: str) -> dict[str, JsonValue]:
    match path:
        case "/team/new":
            return {"team_alias": f"integration-{uuid.uuid4().hex}", "organization_id": organization}
        case "/team/update":
            return {"team_id": team, "organization_id": organization}
        case "/key/generate":
            return {"organization_id": organization}
        case "/key/update":
            return {"key": key, "organization_id": organization}
        case _:
            raise AssertionError(f"No request body for {path}")


def _new_organization(proxy: Gateway, **fields: JsonValue) -> str:
    created: Final = proxy.post(
        "/organization/new", {"organization_alias": f"integration-{uuid.uuid4().hex}", **fields}
    )
    organization: Final = string_value(created["organization_id"])
    assert (
        read_rows(
            'SELECT organization_id FROM "LiteLLM_OrganizationTable" WHERE organization_id = %s',
            (organization,),
            database_url=os.environ["DATABASE_URL"],
        )
        == []
    ), "The replica already has the new organization, so it is not lagging"
    return organization


@pytest.mark.timeout(240)
@pytest.mark.parametrize("path", ORGANIZATION_CALLS)
def test_an_organization_the_replica_has_not_received_yet_is_accepted(
    gateway: Gateway, lagging: Gateway, path: str
) -> None:
    team: Final = f"integration-{uuid.uuid4().hex}"
    key: Final = f"sk-integration-{uuid.uuid4().hex}"
    with gateway.scenario() as replicated:
        lagging.post("/team/new", {"team_id": team})
        lagging.post("/key/generate", {"key": key})
        replicated.team(team_id=team)
        replicated.key(key=key)
        organization: Final = _new_organization(lagging)

        response: Final = lagging.request("POST", path, _body(path, organization, team, key))

        assert response.status_code == 200, response.text
        stored: Final = (
            'SELECT organization_id FROM "LiteLLM_TeamTable" WHERE organization_id = %s'
            if path.startswith("/team/")
            else 'SELECT organization_id FROM "LiteLLM_VerificationToken" WHERE organization_id = %s'
        )
        assert lagging.rows(stored, (organization,)) == [{"organization_id": organization}]


@pytest.mark.timeout(240)
def test_the_budget_of_an_organization_the_replica_has_not_received_yet_still_caps_its_teams(lagging: Gateway) -> None:
    organization: Final = _new_organization(lagging, max_budget=10)

    refused: Final = lagging.request("POST", "/team/new", {"organization_id": organization, "max_budget": 20})
    accepted: Final = lagging.request("POST", "/team/new", {"organization_id": organization, "max_budget": 5})

    assert refused.status_code == 400 and "exceeds organization's max_budget" in refused.text, refused.text
    assert accepted.status_code == 200, accepted.text


def _assert_a_new_key_joins(lagging: Gateway, path: str, *, team: str, organization: str) -> None:
    response: Final = lagging.request("POST", path, {"team_id": team})

    assert response.status_code == 200, response.text
    assert lagging.rows(
        'SELECT team_id FROM "LiteLLM_VerificationToken" WHERE organization_id = %s', (organization,)
    ) == [{"team_id": team}]


@pytest.mark.timeout(240)
def test_a_team_over_the_budget_of_an_organization_the_replica_has_not_received_yet_cannot_move_into_it(
    gateway: Gateway, lagging: Gateway
) -> None:
    team: Final = f"integration-{uuid.uuid4().hex}"
    with gateway.scenario() as replicated:
        lagging.post("/team/new", {"team_id": team, "max_budget": 20})
        replicated.team(team_id=team, max_budget=20)
        organization: Final = _new_organization(lagging, max_budget=10)

        refused: Final = lagging.request("POST", "/team/update", {"team_id": team, "organization_id": organization})

        assert refused.status_code == 403 and "than the organization's max_budget" in refused.text, refused.text
        assert lagging.rows('SELECT organization_id FROM "LiteLLM_TeamTable" WHERE team_id = %s', (team,)) == [
            {"organization_id": None}
        ]


@pytest.mark.timeout(240)
def test_a_key_joins_the_organization_of_a_new_team_before_the_replica_receives_either(lagging: Gateway) -> None:
    organization: Final = _new_organization(lagging)
    team: Final = string_value(lagging.post("/team/new", {"organization_id": organization})["team_id"])

    _assert_a_new_key_joins(lagging, "/key/generate", team=team, organization=organization)


@pytest.mark.timeout(240)
def test_a_service_account_key_joins_the_new_organization_its_team_just_moved_to(
    gateway: Gateway, lagging: Gateway
) -> None:
    team: Final = f"integration-{uuid.uuid4().hex}"
    with gateway.scenario() as replicated:
        lagging.post("/team/new", {"team_id": team})
        replicated.team(team_id=team)
        organization: Final = _new_organization(lagging)
        lagging.post("/team/update", {"team_id": team, "organization_id": organization})

        _assert_a_new_key_joins(lagging, "/key/service-account/generate", team=team, organization=organization)


@pytest.mark.timeout(240)
def test_the_mcp_servers_of_an_organization_the_replica_has_not_received_yet_still_limit_its_keys(
    lagging: Gateway,
) -> None:
    def generate_key_for(server: str) -> httpx.Response:
        organization: Final = _new_organization(lagging, object_permission={"mcp_servers": [ALLOWED_SERVER]})
        permission: Final[dict[str, JsonValue]] = {"mcp_servers": [server], "mcp_auth_profiles": {server: "default"}}
        return lagging.request(
            "POST", "/key/generate", {"organization_id": organization, "object_permission": permission}
        )

    refused: Final = generate_key_for(OTHER_SERVER)
    accepted: Final = generate_key_for(ALLOWED_SERVER)

    assert refused.status_code == 400 and "accessible server ID" in refused.text, refused.text
    assert accepted.status_code == 200, accepted.text


@pytest.mark.timeout(240)
@pytest.mark.parametrize("path", ORGANIZATION_CALLS)
def test_an_organization_in_neither_database_gets_the_same_error_as_on_an_up_to_date_proxy(
    gateway: Gateway, lagging: Gateway, path: str
) -> None:
    team: Final = f"integration-{uuid.uuid4().hex}"
    key: Final = f"sk-integration-{uuid.uuid4().hex}"
    missing: Final = f"missing-{uuid.uuid4().hex}"
    with gateway.scenario() as replicated:
        lagging.post("/team/new", {"team_id": team})
        lagging.post("/key/generate", {"key": key})
        replicated.team(team_id=team)
        replicated.key(key=key)

        body: Final = _body(path, missing, team, key)
        up_to_date: Final = gateway.request("POST", path, body)
        behind: Final = lagging.request("POST", path, body)

        assert missing in string_value(object_value(up_to_date.json()["error"])["message"]), up_to_date.text
        assert (behind.status_code, behind.json()) == (
            up_to_date.status_code,
            up_to_date.json(),
        )
        assert behind.status_code >= 400
