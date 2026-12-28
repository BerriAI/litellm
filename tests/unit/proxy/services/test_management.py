"""Adding services and listing what a caller can use, on the real routes behind real auth."""

from collections.abc import Mapping
from typing import Final

import pytest
from fastapi import HTTPException

import litellm.proxy.proxy_server as server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.management_helpers.object_permission_utils import reject_admin_only_grant_change
from litellm.proxy.services.configured import load_configured_services, refuse_names_in_config_and_database
from litellm.proxy.services.endpoints import management_router, router
from litellm.repositories.service_repository import ServiceRepository
from tests._master_key import MASTER_KEY
from tests.unit.proxy.agent_sessions.conftest import platform_key
from tests.unit.proxy.agent_sessions.running_proxy import TOKEN, Proxy, refusal

STRIPE: Final = {
    "name": "stripe",
    "url": "https://api.example.com",
    "how_to_use": "Charges are under /v1/charges",
    "auth": [{"in": "header", "name": "Authorization", "prefix": "Bearer", "ref": "agent/stripe"}],
}
DATABASE: Final = {
    "name": "analytics",
    "type": "postgres",
    "host": "db.internal",
    "database": "warehouse",
    "auth": {"username_ref": "agent/user", "password_ref": "agent/password"},
}
PLATFORM: Final = platform_key()
MANAGING: Final = [("POST", ""), ("GET", "/stripe"), ("PUT", "/stripe"), ("DELETE", "/stripe")]


@pytest.fixture(autouse=True)
def services(proxy: Proxy, monkeypatch: pytest.MonkeyPatch) -> object:
    catch_all: Final = proxy.app.router.routes.pop()
    proxy.app.include_router(router)
    proxy.app.include_router(management_router)
    proxy.app.router.routes.append(catch_all)
    monkeypatch.setitem(server.general_settings, "service_secret_prefixes", ["agent/"])
    yield
    load_configured_services(None)


async def admin(proxy: Proxy, method: str, path: str, body: Mapping[str, object] | None = None):
    return await proxy.call(method, path, body, token=MASTER_KEY)


async def as_platform(
    proxy: Proxy,
    method: str,
    path: str,
    body: Mapping[str, object] | None = None,
    *,
    caller: UserAPIKeyAuth = PLATFORM,
):
    """The agent key that starts sessions, past auth, which reads agent rows these fakes don't have."""
    proxy.app.dependency_overrides[user_api_key_auth] = lambda: caller
    try:
        return await proxy.call(method, path, body)
    finally:
        del proxy.app.dependency_overrides[user_api_key_auth]


async def test_an_admin_adds_changes_and_removes_a_service(proxy: Proxy) -> None:
    created: Final = await admin(proxy, "POST", "/v1/services", STRIPE)
    assert (created.status_code, created.json()["allow"]) == (
        201,
        [{"methods": ["GET", "HEAD"], "paths": ["/*"], "approval": None}],
    )
    assert (await admin(proxy, "POST", "/v1/services", STRIPE)).status_code == 409

    changed: Final = await admin(proxy, "PUT", "/v1/services/stripe", {**STRIPE, "url": "https://new.example.com"})
    assert changed.status_code == 200
    assert (await admin(proxy, "GET", "/v1/services/stripe")).json()["url"] == "https://new.example.com"
    assert (await admin(proxy, "PUT", "/v1/services/other", STRIPE)).status_code == 400

    assert (await admin(proxy, "DELETE", "/v1/services/stripe")).status_code == 200
    assert (await admin(proxy, "GET", "/v1/services/stripe")).status_code == 404
    assert (await admin(proxy, "DELETE", "/v1/services/stripe")).status_code == 404


async def test_a_database_is_managed_and_listed_like_any_other_service(proxy: Proxy) -> None:
    for service in (STRIPE, DATABASE):
        assert (await admin(proxy, "POST", "/v1/services", service)).status_code == 201

    stored: Final = (await admin(proxy, "GET", "/v1/services/analytics")).json()
    assert stored.items() >= {**DATABASE, "tls": "required", "source": "default", "enabled": True}.items()
    listed: Final = (await admin(proxy, "GET", "/v1/services")).json()["services"]
    assert [(service["name"], service["type"], service["url"]) for service in listed] == [
        ("stripe", "http", "https://api.example.com"),
        ("analytics", "postgres", "postgres://db.internal/warehouse"),
    ]


@pytest.mark.parametrize("outside", ["username_ref", "password_ref"])
async def test_a_database_login_can_not_name_litellms_own_secrets(proxy: Proxy, outside: str) -> None:
    login: Final = {**DATABASE["auth"], outside: "LITELLM_MASTER_KEY"}
    assert (await admin(proxy, "POST", "/v1/services", {**DATABASE, "auth": login})).status_code == 400
    assert proxy.stores.service.rows == {}


async def test_a_service_can_not_name_litellms_own_secrets(proxy: Proxy) -> None:
    auth: Final = [{**STRIPE["auth"][0], "ref": "LITELLM_MASTER_KEY"}]
    assert (await admin(proxy, "POST", "/v1/services", {**STRIPE, "auth": auth})).status_code == 400
    assert proxy.stores.service.rows == {}


@pytest.mark.parametrize(
    ("source", "ref", "status"),
    [
        ("ops-1password", "ops/stripe/key", 201),
        ("ops-1password", "private/stripe/key", 400),
        ("ops-1password", "agent/stripe", 400),
        ("default", "ops/stripe/key", 400),
        ("other-1password", "ops/stripe/key", 400),
    ],
)
async def test_a_service_can_only_name_secrets_its_own_manager_allows(
    proxy: Proxy, source: str, ref: str, status: int
) -> None:
    connect: Final = {"OP_CONNECT_HOST": "http://connect", "OP_CONNECT_TOKEN": "<TOKEN>"}
    ops: Final = {"name": "ops-1password", "key_management_system": "onepassword_connect", "environment": connect}
    load_configured_services(None, [{**ops, "prefixes": ["ops/"]}])
    body: Final = {**STRIPE, "source": source, "auth": [{**STRIPE["auth"][0], "ref": ref}]}
    assert (await admin(proxy, "POST", "/v1/services", body)).status_code == status


@pytest.mark.parametrize(("method", "path"), MANAGING)
async def test_only_a_proxy_admin_manages_services(proxy: Proxy, method: str, path: str) -> None:
    await admin(proxy, "POST", "/v1/services", STRIPE)
    before: Final = dict(proxy.stores.service.rows)

    assert (await as_platform(proxy, method, f"/v1/services{path}", STRIPE)).status_code == 403
    assert refusal(await proxy.call(method, f"/v1/services{path}", STRIPE, token=TOKEN)) == (403, "route_not_allowed")
    assert proxy.stores.service.rows == before


@pytest.mark.parametrize("marked_for", ["moyai", "another-agent"], ids=["a platform's key", "any other agent's key"])
@pytest.mark.parametrize(("method", "path"), MANAGING)
async def test_an_agents_key_does_not_manage_services_even_when_a_proxy_admin_owns_it(
    proxy: Proxy, method: str, path: str, marked_for: str
) -> None:
    await admin(proxy, "POST", "/v1/services", STRIPE)
    before: Final = dict(proxy.stores.service.rows)
    owned: Final = {"user_role": LitellmUserRoles.PROXY_ADMIN, "user_id": "root"}
    caller: Final = platform_key(marked_for=marked_for).model_copy(update=owned)

    assert (await as_platform(proxy, method, f"/v1/services{path}", STRIPE, caller=caller)).status_code == 403
    assert (await as_platform(proxy, "GET", "/v1/services", caller=caller)).status_code == 403
    assert proxy.stores.service.rows == before


async def test_a_service_from_the_config_file_is_only_changed_there(proxy: Proxy) -> None:
    load_configured_services([STRIPE])

    assert (await admin(proxy, "GET", "/v1/services/stripe")).status_code == 200
    for method, path in (("POST", ""), ("PUT", "/stripe"), ("DELETE", "/stripe")):
        assert (await admin(proxy, method, f"/v1/services{path}", STRIPE)).status_code == 409


async def test_an_admin_sees_every_service_and_where_new_keys_may_be_stored(proxy: Proxy) -> None:
    connect: Final = {"OP_CONNECT_HOST": "http://connect", "OP_CONNECT_TOKEN": "<TOKEN>"}
    ops: Final = {"name": "ops-1password", "key_management_system": "onepassword_connect", "environment": connect}
    load_configured_services([DATABASE], [{**ops, "prefixes": ["ops/"]}])
    await admin(proxy, "POST", "/v1/services", {**STRIPE, "enabled": False})

    seen: Final = await admin(proxy, "GET", "/management/v1/services")

    assert [
        (service["definition"]["name"], service["definition"]["enabled"], service["in_config_file"])
        for service in seen.json()["services"]
    ] == [("analytics", True, True), ("stripe", False, False)]
    stored: Final = seen.json()["services"][1]["definition"]
    assert (await admin(proxy, "PUT", "/v1/services/stripe", stored)).status_code == 200
    assert seen.json()["sources"] == [
        {"name": "default", "prefixes": ["agent/"]},
        {"name": "ops-1password", "prefixes": ["ops/"]},
    ]
    assert "<TOKEN>" not in seen.text


async def test_only_a_proxy_admin_sees_where_keys_are_stored(proxy: Proxy) -> None:
    path: Final = "/management/v1/services"
    assert (await as_platform(proxy, "GET", path)).status_code == 403
    assert (await proxy.call("GET", path, token=TOKEN)).status_code == 403


async def test_a_proxy_does_not_start_with_one_name_in_both_places(proxy: Proxy) -> None:
    await refuse_names_in_config_and_database(ServiceRepository())
    await admin(proxy, "POST", "/v1/services", STRIPE)
    load_configured_services([STRIPE])
    with pytest.raises(ValueError, match="stripe"):
        await refuse_names_in_config_and_database(ServiceRepository())


def _grant(proxy: Proxy, *names: str) -> None:
    proxy.session.standing = {
        **proxy.session.standing,
        "agent_services": list(names),
        "team_services": list(names),
        "stored_services": list(proxy.stores.service.rows.values()),
    }


async def test_a_session_lists_what_it_can_call_and_never_where_the_key_is(proxy: Proxy) -> None:
    await admin(proxy, "POST", "/v1/services", STRIPE)
    await admin(proxy, "POST", "/v1/services", {**STRIPE, "name": "other"})
    proxy.grant(services=["stripe"])
    _grant(proxy, "stripe", "other")

    listed: Final = await proxy.call("GET", "/v1/services")

    assert [(item["name"], item["base_url"], item["how_to_use"]) for item in listed.json()["services"]] == [
        ("stripe", "/apis/stripe", STRIPE["how_to_use"])
    ]
    assert "agent/stripe" not in listed.text


async def test_a_session_that_asked_for_no_service_lists_none(proxy: Proxy) -> None:
    await admin(proxy, "POST", "/v1/services", STRIPE)
    _grant(proxy, "stripe")
    assert (await proxy.call("GET", "/v1/services")).json() == {"services": []}


async def test_a_platform_lists_what_a_session_for_a_team_could_get(proxy: Proxy) -> None:
    await admin(proxy, "POST", "/v1/services", STRIPE)
    _grant(proxy, "stripe")

    listed: Final = await as_platform(proxy, "GET", "/v1/services?team_id=team-b")
    assert [item["name"] for item in listed.json()["services"]] == ["stripe"]

    refused: Final = await as_platform(proxy, "GET", "/v1/services?team_id=team-c")
    assert refusal(refused) == (403, "session_start_not_allowed")
    assert (await as_platform(proxy, "GET", "/v1/services")).status_code == 403


@pytest.mark.parametrize("person", ["user_id=alice", "sso_user_id=okta-1", "email=alice@example.com"])
async def test_a_platform_names_a_person_as_it_does_to_start_a_session(proxy: Proxy, person: str) -> None:
    await admin(proxy, "POST", "/v1/services", STRIPE)
    _grant(proxy, "stripe")
    known: Final = (("user_id", "alice"), ("sso_user_id", "okta-1"), ("email", "alice@example.com"))
    proxy.stores.agent_session.people = {reference: ("alice",) for reference in known}

    listed: Final = await as_platform(proxy, "GET", f"/v1/services?team_id=team-b&{person}")
    assert [item["name"] for item in listed.json()["services"]] == ["stripe"]

    stranger: Final = await as_platform(proxy, "GET", f"/v1/services?team_id=team-b&{person}-other")
    assert refusal(stranger) == (403, "person_not_allowed")
    both: Final = await as_platform(
        proxy, "GET", f"/v1/services?team_id=team-b&{person}&user_id=bob&email=bob@example.com"
    )
    assert both.status_code == 400


async def test_nothing_is_served_while_sessions_are_off(proxy: Proxy, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(server.general_settings, "enable_agent_sessions", False)
    assert refusal(await admin(proxy, "GET", "/v1/services")) == (403, "route_not_allowed")


@pytest.mark.parametrize(("asked", "stored"), [(["a"], None), ([], ["a"]), (["a", "b"], ["a"])])
def test_only_a_proxy_admin_changes_which_services_an_entity_has(asked: list[str], stored: list[str] | None) -> None:
    with pytest.raises(HTTPException) as refused:
        reject_admin_only_grant_change({"services": asked}, {"services": stored}, False)
    assert refused.value.status_code == 403
    reject_admin_only_grant_change({"services": asked}, {"services": stored}, True)
    reject_admin_only_grant_change({"services": None}, {"services": stored}, False)
    reject_admin_only_grant_change({"services": asked}, {"services": asked}, False)
