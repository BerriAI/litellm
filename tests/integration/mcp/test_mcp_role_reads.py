"""When roles are read, when they are not, and what happens when they cannot be."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Final

import psycopg
import pytest
from integration._support.client import Gateway, Scenario
from integration._support.database import read_rows
from integration._support.mcp import McpCaller, mcp_peer, register_mcp, tool_names
from integration._support.roles import Person, person, unique

pytestmark: Final = pytest.mark.xdist_group("role_tables")
RPM: Final = 'SELECT rpm FROM "LiteLLM_MCPServerTable" WHERE server_id = %s'


@contextmanager
def _nobody_can_read_roles() -> Iterator[None]:
    """Any statement on the role tables waits until this ends, so whatever answers in time read no role."""
    with psycopg.connect(os.environ["DATABASE_URL"]) as holder:
        holder.execute('LOCK TABLE "LiteLLM_RoleAssignment", "LiteLLM_Role" IN ACCESS EXCLUSIVE MODE')
        yield
        holder.rollback()


@contextmanager
def _renamed(table: str, column: str | None = None) -> Iterator[None]:
    away: Final = f"{column or table}_away"
    target: Final = f'COLUMN "{column}" TO "{away}"' if column else f'TO "{away}"'
    back: Final = f'COLUMN "{away}" TO "{column}"' if column else f'TO "{table}"'
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as admin:
        admin.execute(f'ALTER TABLE "{table}" RENAME {target}')
        try:
            yield
        finally:
            admin.execute(f'ALTER TABLE "{table if column else away}" RENAME {back}')


def _set_rpm(gateway: Gateway, key: str, server_id: str, rpm: int) -> tuple[int, str]:
    response: Final = gateway.request("PUT", "/v1/mcp/server", {"server_id": server_id, "rpm": rpm}, key=key)
    return response.status_code, response.text


def _lists_and_calls(client: McpCaller, add: str, server_id: str) -> None:
    assert client.initialize().ok
    listed: Final = client.list_tools()
    assert listed.ok and len([name for name in listed.tools if name.endswith("add")]) == 5, listed.raw
    called: Final = client.call(add, {"a": 2, "b": 3}, server_id)
    assert (called.ok, called.text) == (True, "5"), called.raw


def test_model_calls_mcp_clients_and_proxy_admins_never_read_roles(scenario: Scenario) -> None:
    with mcp_peer() as peer:
        servers: Final = tuple(register_mcp(scenario, peer, unique("srv")) for _ in range(5))
        model: Final = scenario.model()
        someone: Final = person(scenario, "mcp-admin", object_permission={"mcp_servers": list(servers)})
        add: Final = tool_names(scenario.gateway, someone.key, servers[0])["add"]
        clients: Final = tuple(McpCaller(scenario.gateway, someone.key, entry) for entry in ("mcp", "rest"))

        with _nobody_can_read_roles():
            assert scenario.gateway.chat(model, key=someone.key)["choices"]
            for client in clients:
                _lists_and_calls(client, add, servers[0])
            assert _set_rpm(scenario.gateway, scenario.gateway.key, servers[0], 9)[0] == 202
            assert scenario.gateway.request("GET", "/v1/mcp/server").status_code == 200


def test_a_key_made_by_a_role_holder_reaches_no_server_the_role_only_shows(scenario: Scenario) -> None:
    with mcp_peer() as peer:
        server_id: Final = register_mcp(scenario, peer, unique("srv"))
        admin: Final = person(scenario, "mcp-admin")
        client: Final = McpCaller(scenario.gateway, admin.key, "mcp")
        assert not [name for name in client.list_tools().tools if name.endswith("add")]
        peer.drain()
        assert not McpCaller(scenario.gateway, admin.key, "rest").call("add", {"a": 1, "b": 1}, server_id).ok
        assert peer.drain() == ()


@pytest.mark.timeout(120)
def test_roles_that_cannot_be_read_are_an_error_and_never_none(scenario: Scenario) -> None:
    with mcp_peer() as peer:
        server_id: Final = register_mcp(scenario, peer, unique("srv"))
    operator: Final = person(scenario, "mcp-operator")

    with _renamed("LiteLLM_RoleAssignment", "user_id"):
        broken: Final = _set_rpm(scenario.gateway, operator.key, server_id, 5)
    with _nobody_can_read_roles():
        stalled: Final = _set_rpm(scenario.gateway, operator.key, server_id, 6)

    assert (broken[0], stalled[0]) == (503, 503), (broken, stalled)
    assert "could not read your roles" in broken[1]
    assert read_rows(RPM, (server_id,)) == [{"rpm": None}]
    assert _set_rpm(scenario.gateway, operator.key, server_id, 7)[0] == 202


def test_before_the_migration_runs_everyone_has_no_role(scenario: Scenario) -> None:
    with mcp_peer() as peer:
        server_id: Final = register_mcp(scenario, peer, unique("srv"))
    operator: Final = person(scenario, "mcp-operator")
    with _renamed("LiteLLM_RoleAssignment"):
        assert _set_rpm(scenario.gateway, operator.key, server_id, 5)[0] == 403
        assert scenario.gateway.request("GET", "/v1/mcp/server", key=operator.key).status_code == 200


def test_an_impersonated_request_has_the_targets_roles(scenario: Scenario) -> None:
    actor: Final = person(scenario, "mcp-auditor", permissions={"impersonate": True})
    plain: Final = person(scenario)
    auditor: Final = person(scenario, "mcp-auditor")

    def audit_as(who: Person) -> int:
        headers: Final = {"X-LiteLLM-Impersonate-User": who.user_id}
        return scenario.gateway.request("GET", "/audit", key=actor.key, headers=headers).status_code

    assert audit_as(auditor) == 200
    assert audit_as(plain) in (401, 403)
