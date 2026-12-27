import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Final

import psycopg
from integration._support.client import Gateway, Scenario, eventually, object_value
from integration._support.database import read_rows, write_rows
from integration._support.sign_in import signed_in
from pydantic import JsonValue

from . import test_role_assignment as assignment

ROLES: Final = assignment.ROLES
two_proxies: Final = assignment.two_proxies
RUN_A_GUARDRAIL: Final = "/guardrails/apply_guardrail"
NOT_SAVED: Final[dict[str, JsonValue]] = {"guardrail_name": "not-saved", "text": "hi"}


def _create(proxy: Gateway, scenario: Scenario, *permissions: str) -> dict[str, object]:
    response: Final = proxy.request(
        "POST", ROLES, {"name": f"custom-{uuid.uuid4().hex}", "permissions": list(permissions)}
    )
    assert response.status_code == 201, response.text
    role: Final = object_value(response.json())
    scenario.cleanups.callback(write_rows, 'DELETE FROM "LiteLLM_Role" WHERE role_id = %s', (str(role["role_id"]),))
    return role


def _update(role: dict[str, object], *permissions: str) -> dict[str, object]:
    return {"name": str(role["name"]), "permissions": list(permissions), "version": int(str(role["version"]))}


def _run_status(proxy: Gateway, key: str) -> int:
    return proxy.request("POST", RUN_A_GUARDRAIL, NOT_SAVED, key=key).status_code


def test_removing_a_permission_closes_its_route_on_the_other_proxy_at_the_next_call(
    scenario: Scenario, two_proxies: tuple[Gateway, ...]
) -> None:
    first, second = two_proxies
    user_id: Final = scenario.user(user_role="internal_user")
    key: Final = signed_in(first, scenario, user_id)
    role: Final = _create(first, scenario, "guardrail.test", "guardrail.read")
    role_id: Final = str(role["role_id"])
    assert _run_status(second, key) == 401
    assert assignment._give(first, scenario, user_id, role_id) == 204
    assert _run_status(second, key) == 404

    assert first.request("PUT", f"{ROLES}/{role_id}", _update(role, "guardrail.read")).status_code == 200

    assert _run_status(second, key) == 401
    assert first.request("DELETE", f"{ROLES}/{role_id}").status_code == 409
    assert first.request("DELETE", f"{assignment._roles_of(user_id)}/{role_id}").status_code == 204
    assert first.request("DELETE", f"{ROLES}/{role_id}").status_code == 204
    actions: Final = eventually(
        lambda: read_rows(
            'SELECT action FROM "LiteLLM_AuditLog" WHERE object_id = %s AND table_name = %s ORDER BY updated_at',
            (role_id, "LiteLLM_Role"),
        ),
        lambda found: len(found) >= 3,
        seconds=30,
    )
    assert [row["action"] for row in actions] == ["created", "updated", "deleted"]


def test_of_two_updates_at_one_version_one_wins(scenario: Scenario, two_proxies: tuple[Gateway, ...]) -> None:
    with ThreadPoolExecutor(max_workers=2) as pool:
        for _ in range(10):
            role = _create(two_proxies[0], scenario, "guardrail.read")
            path = f"{ROLES}/{role['role_id']}"
            body = _update(role, "guardrail.test")
            answers = [pool.submit(proxy.request, "PUT", path, body) for proxy in two_proxies]
            assert sorted(answer.result().status_code for answer in answers) == [200, 409]


def _left_behind(role_id: str) -> bool:
    return bool(
        read_rows(
            'SELECT 1 AS found FROM "LiteLLM_RoleAssignment" a WHERE a.role_id = %s'
            ' AND NOT EXISTS (SELECT 1 FROM "LiteLLM_Role" r WHERE r.role_id = a.role_id)',
            (role_id,),
        )
    )


def test_a_delete_waits_for_a_give_that_is_under_way(scenario: Scenario, two_proxies: tuple[Gateway, ...]) -> None:
    first, second = two_proxies
    user_id: Final = scenario.user(user_role="internal_user")
    role_id: Final = str(_create(first, scenario, "guardrail.test")["role_id"])
    scenario.cleanups.callback(first.request, "DELETE", f"{assignment._roles_of(user_id)}/{role_id}")

    def waiting() -> int:
        return len(
            read_rows(
                "SELECT 1 AS found FROM pg_locks l JOIN pg_database d ON d.oid = l.database"
                " WHERE l.locktype = 'advisory' AND NOT l.granted AND d.datname = current_database()",
                (),
            )
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        with psycopg.connect(os.environ["DATABASE_URL"]) as holder:
            holder.execute("SELECT pg_advisory_xact_lock(hashtext('litellm.role_grant'), hashtext(%s))", (user_id,))
            given = pool.submit(assignment._give, second, scenario, user_id, role_id)
            eventually(waiting, lambda found: found == 1, seconds=8)
            deleted = pool.submit(first.request, "DELETE", f"{ROLES}/{role_id}")
            eventually(lambda: deleted.done() or waiting() == 2, bool, seconds=8)
        outcome: Final = (deleted.result().status_code, given.result())

    assert outcome == (409, 204), outcome
    assert not _left_behind(role_id)


def test_the_custom_role_routes_do_not_exist_while_roles_are_off(gateway: Gateway) -> None:
    body: Final = {"name": "x", "permissions": ["guardrail.test"], "version": 1}
    for method, path in (("POST", ROLES), ("PUT", f"{ROLES}/nothing"), ("DELETE", f"{ROLES}/nothing")):
        response = gateway.request(method, path, body)
        assert (response.status_code, response.json()) == (404, {"detail": "Not Found"}), (method, path)
