from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final

import pytest
from integration._support.client import Gateway, Scenario, eventually
from integration._support.database import read_rows, write_rows
from integration._support.process import graceful_stop_seconds, owned_proxy
from integration._support.roles import ROLES, assign, custom_role, person, role_of_user, roles_of_user, unique

OWNED_PROXY_TIMEOUT: Final = int(2 * graceful_stop_seconds() + 120)
ASSIGNED: Final = 'SELECT role_id FROM "LiteLLM_RoleAssignment" WHERE user_id = %s ORDER BY role_id'
MY_PERMISSIONS: Final = "/management/v1/users/me/permissions"


def _held(gateway: Gateway, key: str) -> list[str]:
    response: Final = gateway.request("GET", MY_PERMISSIONS, key=key)
    assert response.status_code == 200, response.text
    return response.json()["permissions"]


def _edit(role_id: str, version: int, *permissions: str) -> tuple[str, str, dict[str, object]]:
    return "PUT", f"{ROLES}/{role_id}", {"name": unique(), "permissions": list(permissions), "version": version}


def test_roles_add_up_and_an_assignment_is_one_row_however_often_it_is_made(scenario: Scenario) -> None:
    reader: Final = custom_role(scenario, "mcp.server.config.read")
    someone: Final = person(scenario, reader, "mcp-viewer")
    with ThreadPoolExecutor(2) as admins:
        tuple(admins.map(lambda _: assign(scenario.gateway, someone.user_id, "mcp-viewer"), range(4)))

    assert read_rows(ASSIGNED, (someone.user_id,)) == [{"role_id": role} for role in sorted((reader, "mcp-viewer"))]
    assert _held(scenario.gateway, someone.key) == ["mcp.server.config.read", "mcp.server.read"]

    removals: Final = [
        scenario.gateway.request("DELETE", role_of_user(someone.user_id, reader)).status_code for _ in range(2)
    ]
    assert removals == [204, 204]
    assert _held(scenario.gateway, someone.key) == ["mcp.server.read"]


def test_a_user_id_with_a_slash_holds_a_role_like_any_other(scenario: Scenario) -> None:
    user_id: Final = scenario.user(user_id=f"team/{unique()}")
    assign(scenario.gateway, user_id, "mcp-viewer")

    listed: Final = scenario.gateway.request("GET", roles_of_user(user_id))
    assert listed.status_code == 200, listed.text
    assert [held["role_id"] for held in listed.json()["roles"]] == ["mcp-viewer"]
    assert scenario.gateway.request("DELETE", role_of_user(user_id, "mcp-viewer")).status_code == 204
    assert read_rows(ASSIGNED, (user_id,)) == []


def test_a_stale_edit_is_refused_and_the_first_save_stays(scenario: Scenario) -> None:
    role_id: Final = custom_role(scenario, "mcp.server.read")
    first: Final = scenario.gateway.request(*_edit(role_id, 1, "mcp.server.config.read"))
    second: Final = scenario.gateway.request(*_edit(role_id, 1, "mcp.server.read", "mcp.server.config.read"))

    assert (first.status_code, first.json()["version"], second.status_code) == (200, 2, 409), second.text
    stored: Final = read_rows('SELECT permissions, version FROM "LiteLLM_Role" WHERE role_id = %s', (role_id,))
    assert stored == [{"permissions": ["mcp.server.config.read"], "version": 2}]


def test_a_role_someone_holds_cannot_be_deleted(scenario: Scenario) -> None:
    role_id: Final = custom_role(scenario, "mcp.server.read")
    someone: Final = person(scenario, role_id)

    assert scenario.gateway.request("DELETE", f"{ROLES}/{role_id}").status_code == 409
    scenario.gateway.request("DELETE", role_of_user(someone.user_id, role_id))
    assert scenario.gateway.request("DELETE", f"{ROLES}/{role_id}").status_code == 204
    assert scenario.gateway.request("DELETE", f"{ROLES}/{role_id}").status_code == 404


def test_an_assignment_to_a_role_that_is_gone_grants_nothing_and_can_be_removed(scenario: Scenario) -> None:
    role_id: Final = custom_role(scenario, "mcp.server.read")
    someone: Final = person(scenario, role_id)
    write_rows('DELETE FROM "LiteLLM_Role" WHERE role_id = %s', (role_id,))

    assert _held(scenario.gateway, someone.key) == []
    listed: Final = scenario.gateway.request("GET", f"/management/v1/users/{someone.user_id}/roles")
    assert [(row["role_id"], row["known"]) for row in listed.json()["roles"]] == [(role_id, False)]
    assert scenario.gateway.request("DELETE", role_of_user(someone.user_id, role_id)).status_code == 204
    assert read_rows(ASSIGNED, (someone.user_id,)) == []


def test_a_permission_from_a_newer_version_grants_nothing_and_survives_an_edit(scenario: Scenario) -> None:
    role_id: Final = custom_role(scenario, "mcp.server.read")
    write_rows(
        'UPDATE "LiteLLM_Role" SET permissions = permissions || ARRAY[%s] WHERE role_id = %s', ("mcp.future", role_id)
    )
    someone: Final = person(scenario, role_id)

    assert _held(scenario.gateway, someone.key) == ["mcp.server.read"]
    kept: Final = scenario.gateway.request(*_edit(role_id, 1, "mcp.server.read", "mcp.future"))
    assert (kept.status_code, kept.json()["unknown_permissions"]) == (200, ["mcp.future"]), kept.text
    added: Final = scenario.gateway.request(*_edit(role_id, 2, "mcp.server.read", "mcp.other"))
    assert (added.status_code, "mcp.other" in added.text) == (400, True), added.text


def test_a_deleted_users_roles_do_not_return_with_a_new_user_of_the_same_id(scenario: Scenario) -> None:
    someone: Final = person(scenario, "mcp-viewer")
    write_rows('DELETE FROM "LiteLLM_UserTable" WHERE user_id = %s', (someone.user_id,))
    scenario.gateway.post("/user/new", {"user_id": someone.user_id, "auto_create_key": False})
    assert read_rows(ASSIGNED, (someone.user_id,)) == []
    assert _held(scenario.gateway, someone.key) == []


@pytest.mark.parametrize(
    "method, path, body",
    [
        ("PUT", f"{ROLES}/mcp-viewer", {"name": "x", "permissions": ["mcp.server.read"], "version": 1}),
        ("DELETE", f"{ROLES}/mcp-viewer", None),
        ("POST", ROLES, {"name": "x", "permissions": ["mcp.unheard.of"]}),
    ],
)
def test_built_in_roles_are_fixed_and_unknown_permissions_are_refused(
    gateway: Gateway, method: str, path: str, body: dict[str, object] | None
) -> None:
    assert gateway.request(method, path, body).status_code == 400


@pytest.mark.parametrize("name", ["mcp viewer", "MCP Viewer"])
def test_a_role_cannot_take_a_built_in_name(gateway: Gateway, name: str) -> None:
    assert gateway.request("POST", ROLES, {"name": name, "permissions": ["mcp.server.read"]}).status_code == 409


@pytest.mark.parametrize("user_role, role_ids", [("internal_user", ("mcp-viewer",)), ("proxy_admin_viewer", ())])
def test_no_role_opens_the_role_routes(scenario: Scenario, user_role: str, role_ids: tuple[str, ...]) -> None:
    someone: Final = person(scenario, *role_ids, user_role=user_role)
    attempts: Final = (
        ("GET", ROLES, None),
        ("POST", ROLES, {"name": unique(), "permissions": ["mcp.server.read"]}),
        ("PUT", role_of_user(someone.user_id, "mcp-operator"), None),
        ("DELETE", role_of_user(someone.user_id, "mcp-operator"), None),
        ("GET", f"/management/v1/users/{someone.user_id}/roles", None),
    )
    refused: Final = {
        (method, path): scenario.gateway.request(method, path, body, key=someone.key).status_code
        for method, path, body in attempts
    }
    assert set(refused.values()) <= {401, 403}, refused
    assert read_rows(ASSIGNED, (someone.user_id,)) == [{"role_id": role} for role in role_ids]


def _refused_as_admin(gateway: Gateway, user_id: str, key: str) -> None:
    refused: Final = gateway.request("PUT", role_of_user(user_id, "mcp-admin"), key=key)
    assert refused.status_code in (401, 403), refused.text
    assert read_rows(ASSIGNED, (user_id,)) == []


def test_an_admin_who_was_demoted_or_deleted_cannot_use_a_cached_token(scenario: Scenario) -> None:
    admin: Final = person(scenario, user_role="proxy_admin")
    assert scenario.gateway.request("GET", ROLES, key=admin.key).status_code == 200
    write_rows("""UPDATE "LiteLLM_UserTable" SET user_role = 'internal_user' WHERE user_id = %s""", (admin.user_id,))
    _refused_as_admin(scenario.gateway, admin.user_id, admin.key)

    write_rows('DELETE FROM "LiteLLM_UserTable" WHERE user_id = %s', (admin.user_id,))
    _refused_as_admin(scenario.gateway, admin.user_id, admin.key)
    scenario.gateway.post("/user/new", {"user_id": admin.user_id, "auto_create_key": False})


def test_each_change_is_in_the_audit_log_with_who_made_it(scenario: Scenario) -> None:
    admin: Final = person(scenario, user_role="proxy_admin")
    target: Final = scenario.user()
    scenario.gateway.request("PUT", role_of_user(target, "mcp-viewer"), key=admin.key)
    scenario.gateway.request("DELETE", role_of_user(target, "mcp-viewer"), key=admin.key)

    rows: Final = eventually(
        lambda: read_rows(
            'SELECT action, changed_by, table_name FROM "LiteLLM_AuditLog" WHERE object_id = %s AND '
            "table_name = 'LiteLLM_RoleAssignment' ORDER BY updated_at",
            (target,),
        ),
        lambda found: len(found) == 2,
    )
    assert [(row["action"], row["changed_by"]) for row in rows] == [
        ("created", admin.user_id),
        ("deleted", admin.user_id),
    ]


@pytest.mark.timeout(OWNED_PROXY_TIMEOUT)
@pytest.mark.shares_worker_state
def test_without_a_license_power_can_be_taken_away_but_not_given(
    gateway: Gateway, scenario: Scenario, tmp_path: Path
) -> None:
    wide: Final = custom_role(scenario, "mcp.server.read", "mcp.server.config.read")
    narrow: Final = custom_role(scenario, "mcp.server.read")
    someone: Final = person(scenario, wide, narrow)
    with owned_proxy(gateway, tmp_path, {}, remove_environment=("LITELLM_LICENSE",)) as unlicensed:
        given: Final = (
            unlicensed.request("POST", ROLES, {"name": unique(), "permissions": ["mcp.server.read"]}),
            unlicensed.request("PUT", role_of_user(someone.user_id, "mcp-viewer")),
            unlicensed.request(*_edit(narrow, 1, "mcp.server.read", "mcp.server.config.read")),
        )
        assert [response.status_code for response in given] == [403, 403, 403]
        assert "LITELLM_LICENSE" in given[0].text
        assert _held(unlicensed, someone.key) == ["mcp.server.config.read", "mcp.server.read"]
        assert unlicensed.request(*_edit(wide, 1, "mcp.server.read")).status_code == 200
        stale: Final = unlicensed.request(*_edit(wide, 1, "mcp.server.read", "mcp.server.config.read"))
        assert (stale.status_code, "role-changed" in stale.text) == (409, True), stale.text
        assert _held(unlicensed, someone.key) == ["mcp.server.read"]
        for role_id in (wide, narrow):
            assert unlicensed.request("DELETE", role_of_user(someone.user_id, role_id)).status_code == 204
        assert _held(unlicensed, someone.key) == []


def test_a_key_limited_to_management_routes_reaches_the_role_routes_only_for_an_admin(scenario: Scenario) -> None:
    limited: Final = {"allowed_routes": ["management_routes"]}
    admin, plain = (person(scenario, user_role=role, **limited) for role in ("proxy_admin", "internal_user"))
    assert scenario.gateway.request("GET", ROLES, key=admin.key).status_code == 200
    assert scenario.gateway.request("GET", ROLES, key=plain.key).status_code in (401, 403)
