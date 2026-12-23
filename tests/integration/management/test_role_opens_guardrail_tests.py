import uuid
from collections.abc import Iterator
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, Scenario, object_value
from integration._support.database import write_rows
from integration._support.process import OwnedState, owned_proxy
from integration._support.sign_in import signed_in
from integration._support.wire import Reply, wire_server
from pydantic import JsonValue

ASSIGN: Final = 'INSERT INTO "LiteLLM_RoleAssignment" (user_id, role_id, assigned_by) VALUES (%s, %s, %s)'
UNASSIGN: Final = 'DELETE FROM "LiteLLM_RoleAssignment" WHERE user_id = %s'
CREATE_ROLE: Final = (
    'INSERT INTO "LiteLLM_Role" (role_id, name, permissions, created_by, updated_by) VALUES (%s, %s, %s, %s, %s)'
)
DELETE_ROLE: Final = 'DELETE FROM "LiteLLM_Role" WHERE role_id = %s'
ROLES_ON: Final = {"LITELLM_ENABLE_ROLES": "true"}
CODE: Final = "def apply_guardrail(inputs, request_data, input_type):\n    return allow()"
TEST_CODE: Final[dict[str, JsonValue]] = {"custom_code": CODE, "test_input": {"texts": ["hello"]}}


@pytest.fixture(scope="module")
def two_proxies(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Gateway, ...]]:
    config: Final = _config_that_may_call_a_local_vendor(tmp_path_factory.mktemp("config"))

    def proxy(name: str) -> AbstractContextManager[Gateway]:
        return owned_proxy(
            session_gateway,
            tmp_path_factory.mktemp(name),
            ROLES_ON,
            config=config,
            state=OwnedState.SHARED_WITH_WORKER,
        )

    with proxy("first") as first, proxy("second") as second:
        yield first, second


def _config_that_may_call_a_local_vendor(directory: Path) -> Path:
    shipped: Final = yaml.safe_load((Path(__file__).parents[1] / "proxy_config.yaml").read_text())
    settings: Final = {**shipped.get("litellm_settings", {}), "user_url_allowed_hosts": ["127.0.0.1"]}
    path: Final = directory / "config.yaml"
    path.write_text(yaml.safe_dump({**shipped, "litellm_settings": settings}))
    return path


def _team_guardrail(scenario: Scenario, proxy: Gateway, api_base: str) -> str:
    team_id: Final = scenario.team()
    name: Final = f"another-teams-guardrail-{uuid.uuid4().hex}"
    registered: Final = proxy.post(
        "/guardrails/register",
        {
            "guardrail_name": name,
            "litellm_params": {"guardrail": "generic_guardrail_api", "mode": "pre_call", "api_base": api_base},
        },
        key=scenario.key(team_id=team_id),
    )
    guardrail_id: Final = str(registered["guardrail_id"])
    scenario.cleanups.callback(proxy.request, "DELETE", f"/guardrails/{guardrail_id}")
    proxy.post(f"/guardrails/submissions/{guardrail_id}/approve", {})
    return name


def _answers(proxy: Gateway, key: str, guardrail: str, **headers: str) -> tuple[int, ...]:
    applied: Final[dict[str, JsonValue]] = {"guardrail_name": guardrail, "text": "hello"}
    return tuple(
        proxy.request("POST", path, body, key=key, headers=headers).status_code
        for path, body in (
            ("/guardrails/test_custom_code", TEST_CODE),
            ("/apply_guardrail", applied),
            ("/guardrails/apply_guardrail", applied),
        )
    )


def _elsewhere(proxy: Gateway, key: str) -> tuple[int, ...]:
    return tuple(
        proxy.request(method, path, body, key=key).status_code
        for method, path, body in (
            ("GET", "/guardrails/submissions", None),
            ("POST", "/guardrails", {"guardrail": {}}),
            ("DELETE", "/guardrails/nothing", None),
            ("POST", "/user/new", {}),
        )
    )


@pytest.mark.parametrize("user_role", ["internal_user", "proxy_admin_viewer"])
def test_guardrail_test_opens_the_two_test_routes_until_the_role_is_removed(
    scenario: Scenario, two_proxies: tuple[Gateway, ...], user_role: str
) -> None:
    first, second = two_proxies
    with wire_server(lambda _: Reply(body=b'{"action": "NONE"}')) as vendor:
        guardrail: Final = _team_guardrail(scenario, first, vendor.url)
        user_id: Final = scenario.user(user_role=user_role)
        key: Final = signed_in(first, scenario, user_id)
        limited: Final = tuple(
            scenario.key(user_id=user_id, allowed_routes=routes)
            for routes in (["llm_api_routes"], ["/guardrails/apply_guardrail"])
        )
        role_id: Final = f"tester-{uuid.uuid4().hex}"
        before: Final = _answers(first, key, guardrail)
        limited_before: Final = tuple(_answers(first, each, guardrail) for each in limited)
        elsewhere_before: Final = _elsewhere(first, key)
        assert set(before).isdisjoint({200})

        write_rows(CREATE_ROLE, (role_id, role_id, ["guardrail.test"], "admin", "admin"))
        scenario.cleanups.callback(write_rows, DELETE_ROLE, (role_id,))
        write_rows(ASSIGN, (user_id, role_id, "admin"))
        scenario.cleanups.callback(write_rows, UNASSIGN, (user_id,))

        assert (_answers(first, key, guardrail), _answers(second, key, guardrail)) == ((200,) * 3, (200,) * 3)
        assert tuple(_answers(first, each, guardrail) for each in limited) == limited_before
        assert _elsewhere(first, key) == elsewhere_before

        acting: Final = _answers(first, first.key, guardrail, **{"X-LiteLLM-Impersonate-User": user_id})
        assert acting[:2] == (200, 200)

        write_rows(UNASSIGN, (user_id,))
        assert (_answers(second, key, guardrail), _answers(first, key, guardrail)) == (before, before)


def test_a_role_changes_nothing_while_roles_are_off(scenario: Scenario, gateway: Gateway) -> None:
    user_id: Final = scenario.user(user_role="internal_user")
    key: Final = scenario.key(user_id=user_id)
    before: Final = gateway.request("POST", "/guardrails/test_custom_code", TEST_CODE, key=key)
    role_id: Final = f"tester-{uuid.uuid4().hex}"
    write_rows(CREATE_ROLE, (role_id, role_id, ["guardrail.test"], "admin", "admin"))
    scenario.cleanups.callback(write_rows, DELETE_ROLE, (role_id,))
    write_rows(ASSIGN, (user_id, role_id, "admin"))
    scenario.cleanups.callback(write_rows, UNASSIGN, (user_id,))
    after: Final = gateway.request("POST", "/guardrails/test_custom_code", TEST_CODE, key=key)
    assert (after.status_code, object_value(after.json()["error"])["message"]) == (
        before.status_code,
        object_value(before.json()["error"])["message"],
    )
