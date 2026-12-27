from typing import Final

import pytest

from litellm.proxy.management.roles.permissions import (
    BUILT_IN_ROLES,
    PERMISSIONS,
    NeedsPermissions,
    Permission,
    known_permissions,
)

INSPECTOR: Final = {"mcp.server.read", "mcp.server.config.read", "mcp.toolset.read", "mcp.server.health.run"}
ROLES: Final = {
    "mcp-viewer": {"mcp.server.read"},
    "mcp-operator": {*INSPECTOR, "mcp.server.limits.update"},
    "mcp-auditor": {*INSPECTOR, "mcp.logs.read", "mcp.audit.read"},
    "mcp-security-reviewer": {*INSPECTOR, "mcp.submission.read", "mcp.submission.decide"},
    "mcp-admin": {
        *INSPECTOR,
        "mcp.server.limits.update",
        "mcp.server.metadata.update",
        "mcp.server.connection.update",
        "mcp.server.create",
        "mcp.server.delete",
        "mcp.toolset.write",
        "mcp.submission.read",
        "mcp.submission.decide",
        "mcp.logs.read",
        "mcp.audit.read",
    },
}


def test_built_in_roles_hold_exactly_what_they_advertise() -> None:
    assert {role.role_id: {each.value for each in role.permissions} for role in BUILT_IN_ROLES.values()} == ROLES


def test_every_permission_is_described() -> None:
    assert PERMISSIONS.keys() == set(Permission)
    assert all(info.description for info in PERMISSIONS.values())


def test_permissions_that_can_reach_beyond_their_name_are_marked_trusted() -> None:
    assert {permission.value for permission, info in PERMISSIONS.items() if info.trusted} == {
        "mcp.server.connection.update",
        "mcp.server.create",
        "mcp.toolset.write",
        "guardrail.test",
        "guardrail.create",
        "guardrail.update",
    }


def test_a_name_from_another_version_grants_nothing_beside_one_this_version_knows() -> None:
    assert known_permissions(("mcp.server.read", "mcp.server.teleport")) == {Permission.MCP_SERVER_READ}


def test_naming_no_permission_is_refused_when_written_not_when_called() -> None:
    with pytest.raises(ValueError, match="NeedsProxyAdmin"):
        NeedsPermissions(frozenset())
