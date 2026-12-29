from typing import Final

import pytest

from litellm.proxy.management.roles.permissions import (
    PERMISSIONS,
    ROLE_TEMPLATES,
    NeedsPermissions,
    Permission,
    known_permissions,
)

INSPECTOR: Final = {"mcp.server.read", "mcp.server.config.read", "mcp.toolset.read", "mcp.server.health.run"}
TEMPLATES: Final = {
    "MCP Viewer": {"mcp.server.read"},
    "MCP Operator": {*INSPECTOR, "mcp.server.limits.update"},
    "MCP Auditor": {*INSPECTOR, "mcp.logs.read", "mcp.audit.read"},
    "MCP Security Reviewer": {*INSPECTOR, "mcp.submission.read", "mcp.submission.approve"},
    "MCP Admin": {
        *INSPECTOR,
        "mcp.server.limits.update",
        "mcp.server.metadata.update",
        "mcp.server.connection.update",
        "mcp.server.create",
        "mcp.server.delete",
        "mcp.toolset.create",
        "mcp.toolset.update",
        "mcp.toolset.delete",
        "mcp.submission.read",
        "mcp.submission.approve",
        "mcp.logs.read",
        "mcp.audit.read",
    },
}


def test_templates_hold_exactly_what_they_advertise() -> None:
    assert {each.name: {one.value for one in each.permissions} for each in ROLE_TEMPLATES} == TEMPLATES


def test_every_permission_is_described() -> None:
    assert PERMISSIONS.keys() == set(Permission)
    assert all(info.description for info in PERMISSIONS.values())


def test_permissions_that_can_reach_beyond_their_name_are_marked_sensitive() -> None:
    assert {permission.value for permission, info in PERMISSIONS.items() if info.sensitive} == {
        "mcp.server.connection.update",
        "mcp.server.create",
        "mcp.toolset.create",
        "mcp.toolset.update",
        "guardrail.test",
        "guardrail.create",
        "guardrail.update",
    }


def test_a_name_from_another_version_grants_nothing_beside_one_this_version_knows() -> None:
    assert known_permissions(("mcp.server.read", "mcp.server.teleport")) == {Permission.MCP_SERVER_READ}


def test_naming_no_permission_is_refused_when_written_not_when_called() -> None:
    with pytest.raises(ValueError, match="NeedsProxyAdmin"):
        NeedsPermissions(frozenset())
