import uuid
from collections.abc import Iterator
from typing import Final

import pytest
from integration._support.client import Gateway, Scenario
from integration._support.database import write_rows
from integration._support.mcp_roles import template_role
from integration._support.process import OwnedState, owned_proxy
from integration._support.sign_in import signed_in
from integration._support.roles import roles_on

MINE: Final = "/management/v1/users/me/permissions"
ASSIGN: Final = 'INSERT INTO "LiteLLM_RoleAssignment" (user_id, role_id, assigned_by) VALUES (%s, %s, %s)'
UNASSIGN: Final = 'DELETE FROM "LiteLLM_RoleAssignment" WHERE user_id = %s'
CREATE_ROLE: Final = (
    'INSERT INTO "LiteLLM_Role" (role_id, name, permissions, created_by, updated_by) VALUES (%s, %s, %s, %s, %s)'
)
DELETE_ROLE: Final = 'DELETE FROM "LiteLLM_Role" WHERE role_id = %s'


@pytest.fixture(scope="module")
def two_proxies(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Gateway, ...]]:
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


def _mine(proxy: Gateway, key: str) -> tuple[int, object]:
    response: Final = proxy.request("GET", MINE, key=key)
    return response.status_code, response.json()


def test_a_role_given_or_taken_away_shows_in_the_next_call_on_every_proxy(
    scenario: Scenario, two_proxies: tuple[Gateway, ...]
) -> None:
    first, second = two_proxies
    user_id: Final = scenario.user(user_role="internal_user")
    key: Final = signed_in(first, scenario, user_id)
    role_id: Final = f"tuner-{uuid.uuid4().hex}"
    scenario.cleanups.callback(write_rows, UNASSIGN, (user_id,))
    assert _mine(first, key) == (200, {"permissions": []})

    write_rows(CREATE_ROLE, (role_id, role_id, ["guardrail.test", "from.a.newer.release"], "admin", "admin"))
    scenario.cleanups.callback(write_rows, DELETE_ROLE, (role_id,))
    write_rows(ASSIGN, (user_id, role_id, "admin"))
    write_rows(ASSIGN, (user_id, template_role(scenario, "MCP Viewer"), "admin"))
    write_rows(ASSIGN, (user_id, "mcp-admin", "admin"))  # an id no stored role has grants nothing
    held: Final = (200, {"permissions": ["guardrail.test", "mcp.server.read"]})
    assert (_mine(first, key), _mine(second, key)) == (held, held)

    write_rows(UNASSIGN, (user_id,))
    nothing: Final = (200, {"permissions": []})
    assert (_mine(second, key), _mine(first, key)) == (nothing, nothing)


def test_the_route_answers_404_while_roles_are_off_and_is_documented_as_beta(
    scenario: Scenario, gateway: Gateway
) -> None:
    key: Final = scenario.key(user_id=scenario.user(user_role="internal_user"))
    assert _mine(gateway, key) == (404, {"detail": "Not Found"})
    assert "beta" in gateway.get("/openapi.json")["paths"][MINE]["get"]["description"].lower()
