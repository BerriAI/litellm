from typing import Final

from litellm.proxy.management.roles.permissions import (
    BUILT_IN_ROLES,
    PERMISSIONS,
    Permission,
    known_permissions,
)

ROLES: Final = {
    "mcp-viewer": {"mcp.server.read"},
}


def test_built_in_roles_hold_exactly_what_they_advertise() -> None:
    assert {role.role_id: {each.value for each in role.permissions} for role in BUILT_IN_ROLES.values()} == ROLES


def test_every_permission_is_described() -> None:
    assert PERMISSIONS.keys() == set(Permission)
    assert all(info.description for info in PERMISSIONS.values())


def test_a_name_from_another_version_grants_nothing_beside_one_this_version_knows() -> None:
    assert known_permissions(("mcp.server.read", "mcp.server.teleport")) == {Permission.MCP_SERVER_READ}
