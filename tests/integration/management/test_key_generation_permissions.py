import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from typing import Final

import httpx2 as httpx
import pytest
from pydantic import JsonValue

from tests.integration._support.client import Gateway, Scenario, list_value, object_value, string_value

BURST: Final = 24


@dataclass(frozen=True, slots=True)
class TeamAdminKeys:
    team_id: str
    caller: str
    full_access: str
    management: str


RefusedRequest = Callable[[TeamAdminKeys], tuple[str, dict[str, JsonValue]]]


def _team_admin_keys(scenario: Scenario) -> TeamAdminKeys:
    team_id: Final = scenario.team()
    team_admin: Final = scenario.member(team_id, role="admin")
    return TeamAdminKeys(
        team_id=team_id,
        caller=scenario.key(user_id=team_admin),
        full_access=scenario.key(team_id=team_id, user_id=team_admin, key_type="default"),
        management=scenario.key(team_id=team_id, user_id=team_admin, key_type="management"),
    )


def _team_key_rows(gateway: Gateway, team_id: str) -> list[dict[str, JsonValue]]:
    return gateway.rows(
        'SELECT token, key_alias, allowed_routes FROM "LiteLLM_VerificationToken" WHERE team_id = %s ORDER BY token',
        (team_id,),
    )


def _assert_told_management_needs_a_proxy_admin(response: httpx.Response) -> None:
    assert response.status_code == 403, response.text
    assert "`management` key type" in response.text and "proxy admin" in response.text, response.text


def test_a_non_admin_key_cannot_generate_keys_even_after_an_admin_ui_login(gateway: Gateway) -> None:
    user_id: Final = f"integration-key-owner-{uuid.uuid4().hex}"
    with gateway.scenario() as scenario, httpx.Client(
        base_url=str(gateway.client.base_url), timeout=15, trust_env=False
    ) as browser:
        user_key: Final = scenario.key(user_id=user_id)
        login: Final = browser.post("/login", data={"username": "admin", "password": gateway.key})
        assert login.status_code in (200, 303), login.text
        assert browser.cookies.get("token") is not None

        denied: Final = browser.post(
            "/key/generate",
            json={"user_id": user_id},
            headers={"Authorization": f"Bearer {user_key}"},
        )
        owned_keys: Final = list_value(gateway.get("/key/list", {"user_id": user_id})["keys"])

    assert denied.status_code == 401, denied.text
    error: Final = object_value(denied.json()["error"])
    assert error["type"] == "auth_error"
    assert "Only proxy admin can be used to generate" in str(error["message"])
    assert len(owned_keys) == 1


def test_a_team_admin_asking_for_a_management_key_is_told_it_needs_a_proxy_admin(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        team_id: Final = scenario.team()
        team_admin: Final = scenario.member(team_id, role="admin")
        team_admin_key: Final = scenario.key(user_id=team_admin)

        full_access: Final = gateway.request(
            "POST", "/key/generate", {"team_id": team_id, "key_type": "default"}, key=team_admin_key
        )
        assert full_access.status_code == 200, full_access.text
        scenario.cleanups.callback(scenario.delete_key, string_value(full_access.json()["key"]))

        management: Final = gateway.request(
            "POST", "/key/generate", {"team_id": team_id, "key_type": "management"}, key=team_admin_key
        )

    assert management.status_code == 403, management.text
    message: Final = management.text
    assert "`management` key type" in message
    assert "proxy admin" in message


@pytest.mark.parametrize(
    "refused",
    (
        lambda keys: ("/key/generate", {"team_id": keys.team_id, "allowed_routes": ["management_routes"]}),
        lambda keys: ("/key/service-account/generate", {"team_id": keys.team_id, "key_type": "management"}),
        lambda keys: (
            "/key/service-account/generate",
            {"team_id": keys.team_id, "allowed_routes": ["management_routes"]},
        ),
        lambda keys: (f"/key/{keys.full_access}/regenerate", {"key_type": "management"}),
        lambda keys: ("/key/regenerate", {"key": keys.full_access, "key_type": "management"}),
    ),
    ids=(
        "generate_routes",
        "service_account_key_type",
        "service_account_routes",
        "regenerate_path_key_type",
        "regenerate_body_key_type",
    ),
)
def test_every_key_route_tells_a_team_admin_that_management_needs_a_proxy_admin(
    gateway: Gateway, refused: RefusedRequest
) -> None:
    with gateway.scenario() as scenario:
        keys: Final = _team_admin_keys(scenario)
        path, body = refused(keys)
        before: Final = _team_key_rows(gateway, keys.team_id)
        response: Final = gateway.request("POST", path, body, key=keys.caller)
        after: Final = _team_key_rows(gateway, keys.team_id)

    _assert_told_management_needs_a_proxy_admin(response)
    assert ("`read_only` instead" in response.text) is ("regenerate" not in path), response.text
    assert after == before


@pytest.mark.parametrize(
    "edit",
    (
        lambda keys: {"key": keys.full_access, "allowed_routes": ["management_routes"]},
        lambda keys: {"key": keys.management, "allowed_routes": []},
        lambda keys: {"key": keys.management, "allowed_routes": ["llm_api_routes"]},
    ),
    ids=("full_access_to_management", "management_to_full_access", "management_to_ai_apis"),
)
def test_a_team_admin_editing_key_routes_is_told_only_a_proxy_admin_can_without_key_type_advice(
    gateway: Gateway, edit: Callable[[TeamAdminKeys], dict[str, JsonValue]]
) -> None:
    with gateway.scenario() as scenario:
        keys: Final = _team_admin_keys(scenario)
        before: Final = _team_key_rows(gateway, keys.team_id)
        response: Final = gateway.request("POST", "/key/update", edit(keys), key=keys.caller)
        after: Final = _team_key_rows(gateway, keys.team_id)

    assert response.status_code == 403, response.text
    assert "Only proxy admins" in response.text, response.text
    assert "key_type" not in response.text, response.text
    assert after == before


@pytest.mark.parametrize(
    ("key_type", "routes"),
    (("default", []), ("llm_api", ["llm_api_routes"]), ("read_only", ["info_routes"])),
)
def test_a_team_admin_can_create_each_key_type_the_refusal_suggests(
    gateway: Gateway, key_type: str, routes: list[str]
) -> None:
    with gateway.scenario() as scenario:
        team_id: Final = scenario.team()
        team_admin_key: Final = scenario.key(user_id=scenario.member(team_id, role="admin"))
        response: Final = gateway.request(
            "POST", "/key/generate", {"team_id": team_id, "key_type": key_type}, key=team_admin_key
        )
        assert response.status_code == 200, response.text
        created: Final = object_value(response.json())
        scenario.cleanups.callback(scenario.delete_key, string_value(created["key"]))

    assert (created["key_type"], created["allowed_routes"]) == (key_type, routes)


@pytest.mark.parametrize("resends_routes", (False, True), ids=("alias_only", "resends_stored_routes"))
def test_a_team_admin_can_still_rename_a_management_key_they_own(gateway: Gateway, resends_routes: bool) -> None:
    with gateway.scenario() as scenario:
        keys: Final = _team_admin_keys(scenario)
        alias: Final = f"renamed-{uuid.uuid4().hex}"
        routes: Final[dict[str, JsonValue]] = {"allowed_routes": ["management_routes"]} if resends_routes else {}
        response: Final = gateway.request(
            "POST", "/key/update", {"key": keys.management, "key_alias": alias, **routes}, key=keys.caller
        )
        stored: Final = gateway.rows(
            'SELECT key_alias, allowed_routes FROM "LiteLLM_VerificationToken" WHERE token = %s',
            (sha256(keys.management.encode()).hexdigest(),),
        )

    assert response.status_code == 200, response.text
    assert stored == [{"key_alias": alias, "allowed_routes": ["management_routes"]}]


def test_a_burst_of_team_admin_requests_never_creates_a_management_key(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        team_id: Final = scenario.team()
        team_admin_key: Final = scenario.key(user_id=scenario.member(team_id, role="admin"))
        key_types: Final = tuple("management" if index % 2 else "llm_api" for index in range(BURST))
        with ThreadPoolExecutor(max_workers=BURST) as pool:
            responses: Final = tuple(
                pool.map(
                    lambda key_type: gateway.request(
                        "POST", "/key/generate", {"team_id": team_id, "key_type": key_type}, key=team_admin_key
                    ),
                    key_types,
                )
            )
        created: Final = tuple(string_value(response.json()["key"]) for response in responses if response.is_success)
        for token in created:
            scenario.cleanups.callback(scenario.delete_key, token)
        stored_routes: Final = [row["allowed_routes"] for row in _team_key_rows(gateway, team_id)]

    refusals: Final = tuple(response for response in responses if response.status_code == 403)
    assert [response.status_code for response in responses] == [403 if t == "management" else 200 for t in key_types]
    for refusal in refusals:
        _assert_told_management_needs_a_proxy_admin(refusal)
    assert stored_routes == [["llm_api_routes"]] * (BURST // 2)
