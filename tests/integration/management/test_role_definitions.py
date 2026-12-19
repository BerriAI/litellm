from typing import Final

from integration._support.client import Gateway, Scenario, eventually
from integration._support.database import read_rows, write_rows
from integration._support.roles import ROLES, assign, person, role_of_user, roles_of_user, unique

ASSIGNED: Final = 'SELECT role_id FROM "LiteLLM_RoleAssignment" WHERE user_id = %s ORDER BY role_id'
MY_PERMISSIONS: Final = "/management/v1/users/me/permissions"


def _held(gateway: Gateway, key: str) -> list[str]:
    response: Final = gateway.request("GET", MY_PERMISSIONS, key=key)
    assert response.status_code == 200, response.text
    return response.json()["permissions"]


def test_a_user_id_with_a_slash_holds_a_role_like_any_other(scenario: Scenario) -> None:
    user_id: Final = scenario.user(user_id=f"team/{unique()}")
    assign(scenario.gateway, user_id, "mcp-viewer")

    listed: Final = scenario.gateway.request("GET", roles_of_user(user_id))
    assert listed.status_code == 200, listed.text
    assert [held["role_id"] for held in listed.json()["roles"]] == ["mcp-viewer"]
    assert scenario.gateway.request("DELETE", role_of_user(user_id, "mcp-viewer")).status_code == 204
    assert read_rows(ASSIGNED, (user_id,)) == []


def test_a_deleted_users_roles_do_not_return_with_a_new_user_of_the_same_id(scenario: Scenario) -> None:
    someone: Final = person(scenario, "mcp-viewer")
    write_rows('DELETE FROM "LiteLLM_UserTable" WHERE user_id = %s', (someone.user_id,))
    scenario.gateway.post("/user/new", {"user_id": someone.user_id, "auto_create_key": False})
    assert read_rows(ASSIGNED, (someone.user_id,)) == []
    assert _held(scenario.gateway, someone.key) == []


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


def test_a_key_limited_to_management_routes_reaches_the_role_routes_only_for_an_admin(scenario: Scenario) -> None:
    limited: Final = {"allowed_routes": ["management_routes"]}
    admin, plain = (person(scenario, user_role=role, **limited) for role in ("proxy_admin", "internal_user"))
    assert scenario.gateway.request("GET", ROLES, key=admin.key).status_code == 200
    assert scenario.gateway.request("GET", ROLES, key=plain.key).status_code in (401, 403)
