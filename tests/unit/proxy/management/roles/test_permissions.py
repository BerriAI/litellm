from collections.abc import Iterable, Iterator
from itertools import chain
from typing import Final

import pytest

from litellm.proxy.management.roles.permissions import (
    BUILT_IN_ROLES,
    PERMISSIONS,
    Permission,
    known_permissions,
    permissions_opening,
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
EDIT: Final = {"mcp.server.limits.update", "mcp.server.metadata.update", "mcp.server.connection.update"}
TEST: Final = {"mcp.server.create", "mcp.server.connection.update"}
OPENED: Final = {
    "GET /v1/mcp/server": {"mcp.server.read"},
    "GET /v1/mcp/server/{server_id}": {"mcp.server.read"},
    "GET /v1/mcp/server/{server_id}/tools": {"mcp.server.read"},
    "GET /v1/mcp/server/health": {"mcp.server.health.run"},
    "GET /v1/mcp/discover": {"mcp.server.create"},
    "PUT /v1/mcp/server": EDIT,
    "POST /v1/mcp/server": {"mcp.server.create"},
    "POST /v1/mcp/server/import": {"mcp.server.create"},
    "POST /mcp-rest/test/connection": TEST,
    "POST /mcp-rest/test/tools/list": TEST,
    "DELETE /v1/mcp/server/{server_id}": {"mcp.server.delete"},
    "GET /v1/mcp/server/submissions": {"mcp.submission.read"},
    "PUT /v1/mcp/server/{server_id}/approve": {"mcp.submission.decide"},
    "PUT /v1/mcp/server/{server_id}/reject": {"mcp.submission.decide"},
    "GET /v1/mcp/toolset": {"mcp.toolset.read"},
    "GET /v1/mcp/toolset/{toolset_id}": {"mcp.toolset.read"},
    "POST /v1/mcp/toolset": {"mcp.toolset.write"},
    "PUT /v1/mcp/toolset": {"mcp.toolset.write"},
    "DELETE /v1/mcp/toolset/{toolset_id}": {"mcp.toolset.write"},
    "GET /v1/mcp/logs": {"mcp.logs.read"},
    "GET /audit": {"mcp.audit.read"},
    "GET /audit/{id}": {"mcp.audit.read"},
    "GET /guardrails/{guardrail_id}": {"guardrail.read"},
    "GET /guardrails/{guardrail_id}/info": {"guardrail.read"},
    "POST /guardrails/test_custom_code": {"guardrail.test"},
    "POST /guardrails/apply_guardrail": {"guardrail.test"},
    "POST /apply_guardrail": {"guardrail.test"},
    "POST /guardrails": {"guardrail.create"},
    "PATCH /guardrails/{guardrail_id}": {"guardrail.update"},
    "DELETE /guardrails/{guardrail_id}": {"guardrail.delete"},
    "POST /guardrails/submissions/{guardrail_id}/approve": {"guardrail.approve"},
    "POST /guardrails/submissions/{guardrail_id}/reject": {"guardrail.approve"},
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


def _with_each_method(path: str, methods: Iterable[str]) -> Iterator[str]:
    return (f"{method.upper()} {path}" for method in methods)


def _mounted() -> set[str]:
    from litellm.proxy.proxy_server import app

    documented: Final = (_with_each_method(path, methods) for path, methods in app.openapi()["paths"].items())
    served: Final = (_with_each_method(route.path, getattr(route, "methods", None) or ()) for route in app.routes)
    return set(chain.from_iterable(chain(documented, served)))


def test_each_route_opens_to_exactly_these_permissions_and_no_other_route_opens() -> None:
    mounted: Final = _mounted()
    assert OPENED.keys() <= mounted
    opened: Final = {route: permissions_opening(*route.split(" ", 1)) for route in mounted}
    assert {route: {each.value for each in held} for route, held in opened.items() if held} == OPENED


@pytest.mark.parametrize("method, template", [("GET", None), ("GET", ""), ("DELETE", "/v1/mcp/server")])
def test_a_route_nobody_listed_opens_to_no_role(method: str, template: str | None) -> None:
    assert permissions_opening(method, template) == frozenset()


def test_the_method_is_matched_in_any_case() -> None:
    assert permissions_opening("put", "/v1/mcp/server") == permissions_opening("PUT", "/v1/mcp/server")


def test_a_name_from_another_version_grants_nothing_beside_one_this_version_knows() -> None:
    assert known_permissions(("mcp.server.read", "mcp.server.teleport")) == {Permission.MCP_SERVER_READ}
