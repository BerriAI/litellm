"""People who hold MCP permissions through a role, and saved servers for them to act on."""

import uuid
from collections.abc import Iterator
from typing import Final

import pytest

from litellm.proxy.management.roles.permissions import ROLE_TEMPLATES

from .client import Gateway, Scenario, object_value
from .database import read_rows, write_rows
from .process import OwnedState, owned_proxy
from .roles import roles_on
from .sign_in import signed_in

ASSIGN: Final = 'INSERT INTO "LiteLLM_RoleAssignment" (user_id, role_id, assigned_by) VALUES (%s, %s, %s)'
CREATE_ROLE: Final = (
    'INSERT INTO "LiteLLM_Role" (role_id, name, permissions, created_by, updated_by) VALUES (%s, %s, %s, %s, %s)'
)
ADMIN_ONLY: Final = {"detail": {"error": "Only a proxy admin can do this. No role includes it."}}
STORED: Final = 'SELECT to_jsonb(s) AS stored FROM "LiteLLM_MCPServerTable" s WHERE server_id = %s'


def two_role_proxies(
    session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[tuple[Gateway, Gateway]]:
    """Two proxies with roles on, so that a change made through one is judged by the other."""
    with (
        owned_proxy(
            session_gateway,
            tmp_path_factory.mktemp("first"),
            {},
            config=roles_on(tmp_path_factory.mktemp("config")),
            state=OwnedState.SHARED_WITH_WORKER,
        ) as first,
        owned_proxy(
            session_gateway,
            tmp_path_factory.mktemp("second"),
            {},
            config=roles_on(tmp_path_factory.mktemp("config")),
            state=OwnedState.SHARED_WITH_WORKER,
        ) as second,
    ):
        yield first, second


def template_role(scenario: Scenario, template: str, *, database_url: str | None = None) -> str:
    """The id of a stored role that holds what this template fills in."""
    role_id: Final = f"from-template-{uuid.uuid4().hex}"
    held: Final = next(each.permissions for each in ROLE_TEMPLATES if each.name == template)
    values: Final = (role_id, role_id, sorted(each.value for each in held), "admin", "admin")
    write_rows(CREATE_ROLE, values, database_url=database_url)
    remove: Final = 'DELETE FROM "LiteLLM_Role" WHERE role_id = %s'
    scenario.cleanups.callback(write_rows, remove, (role_id,), database_url=database_url)
    return role_id


def person(scenario: Scenario, *permissions: str, **fields: str) -> str:
    """A user who holds these permissions through a role. No permissions, no role."""
    user_id: Final = scenario.user(**{"user_role": "internal_user", **fields})
    if not permissions:
        return user_id
    role_id: Final = f"custom-{uuid.uuid4().hex}"
    write_rows(CREATE_ROLE, (role_id, role_id, list(permissions), "admin", "admin"))
    scenario.cleanups.callback(write_rows, 'DELETE FROM "LiteLLM_Role" WHERE role_id = %s', (role_id,))
    write_rows(ASSIGN, (user_id, role_id, "admin"))
    scenario.cleanups.callback(write_rows, 'DELETE FROM "LiteLLM_RoleAssignment" WHERE user_id = %s', (user_id,))
    return user_id


def holder(scenario: Scenario, *permissions: str, **fields: str) -> str:
    """The key of a signed-in person who holds these permissions through a role."""
    return signed_in(scenario.gateway, scenario, person(scenario, *permissions, **fields))


def saved_server(proxy: Gateway, scenario: Scenario, **fields: object) -> str:
    name: Final = f"roles_{uuid.uuid4().hex[:12]}"
    body: Final = {
        "server_name": name,
        "alias": name,
        "url": "https://example.com/mcp?key=zq-stored",
        "transport": "http",
        "static_headers": {"X-Token": "zq-header"},
        **fields,
    }
    response: Final = proxy.request("POST", "/v1/mcp/server", body)
    assert response.status_code == 201, response.text
    server_id: Final = str(response.json()["server_id"])
    scenario.cleanups.callback(proxy.request, "DELETE", f"/v1/mcp/server/{server_id}")
    return server_id


def stored_rows(server_id: str) -> list[dict[str, object]]:
    return [object_value(row["stored"]) for row in read_rows(STORED, (server_id,))]
