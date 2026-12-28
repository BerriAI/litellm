import os
import uuid
from collections.abc import Iterator
from typing import Final

import pytest
from pydantic import JsonValue

from tests.integration._support.client import Gateway, gateway_from_environment, object_value, string_value
from tests.integration._support.database import read_rows
from tests.integration._support.process import OwnedState, owned_proxy

ORGANIZATION_CALLS: Final = ("/team/new", "/team/update", "/key/generate", "/key/update")


@pytest.fixture(scope="module")
def lagging(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    """A proxy whose read replica is another database, so nothing it writes ever reaches the replica."""
    with (
        gateway_from_environment() as shared,
        owned_proxy(
            shared,
            tmp_path_factory.mktemp("lagging"),
            {"DATABASE_URL_READ_REPLICA": os.environ["DATABASE_URL"]},
            state=OwnedState.PRIVATE,
        ) as proxy,
    ):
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


@pytest.mark.timeout(240)
@pytest.mark.parametrize("path", ORGANIZATION_CALLS)
def test_an_organization_in_neither_database_gets_the_same_error_as_without_a_replica(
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
        without_replica: Final = gateway.request("POST", path, body)
        with_replica: Final = lagging.request("POST", path, body)

        assert missing in string_value(object_value(without_replica.json()["error"])["message"]), without_replica.text
        assert (with_replica.status_code, with_replica.json()) == (
            without_replica.status_code,
            without_replica.json(),
        )
        assert with_replica.status_code >= 400
