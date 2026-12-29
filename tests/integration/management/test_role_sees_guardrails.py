"""What `guardrail.read` and `guardrail.submission.read` open on the four guardrail read routes, and that no setting comes with it."""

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

ASSIGN: Final = 'INSERT INTO "LiteLLM_RoleAssignment" (user_id, role_id, assigned_by) VALUES (%s, %s, %s)'
UNASSIGN: Final = 'DELETE FROM "LiteLLM_RoleAssignment" WHERE user_id = %s'
CREATE_ROLE: Final = (
    'INSERT INTO "LiteLLM_Role" (role_id, name, permissions, created_by, updated_by) VALUES (%s, %s, %s, %s, %s)'
)
DELETE_ROLE: Final = 'DELETE FROM "LiteLLM_Role" WHERE role_id = %s'
# Written by hand from the design: every other permission opens none of these routes.
OPENS_THE_READS: Final = ("guardrail.read", "guardrail.submission.read")
OPENS_NOTHING: Final = (
    "guardrail.test",
    "guardrail.create",
    "guardrail.update",
    "guardrail.delete",
    "guardrail.submission.approve",
    "mcp.server.read",
    "mcp.submission.read",
    "mcp.audit.read",
)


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


def _give(scenario: Scenario, user_id: str, *permissions: str) -> None:
    role_id: Final = f"custom-{uuid.uuid4().hex}"
    write_rows(CREATE_ROLE, (role_id, role_id, list(permissions), "admin", "admin"))
    scenario.cleanups.callback(write_rows, DELETE_ROLE, (role_id,))
    write_rows(ASSIGN, (user_id, role_id, "admin"))


def _submit(scenario: Scenario, proxy: Gateway, secret: str) -> tuple[str, str]:
    name: Final = f"role-{uuid.uuid4().hex[:10]}"
    response: Final = proxy.request(
        "POST",
        "/guardrails/register",
        {
            "guardrail_name": name,
            "litellm_params": {
                "guardrail": "generic_guardrail_api",
                "mode": "pre_call",
                "api_base": f"https://example.com/{secret}?token={secret}-query",
                "api_key": f"{secret}-key",
                "headers": {"X-Token": secret},
            },
            "guardrail_info": {"description": f"about {name}", "note": f"{secret}-note"},
        },
        key=scenario.key(team_id=scenario.team()),
    )
    assert response.status_code == 200, response.text
    guardrail_id: Final = response.json()["guardrail_id"]
    scenario.cleanups.callback(proxy.request, "DELETE", f"/guardrails/{guardrail_id}")
    return guardrail_id, name


def _answers(proxy: Gateway, key: str, guardrail_id: str, name: str) -> tuple[tuple[int, object], ...]:
    """The four read routes, the two lists cut down to this guardrail."""
    listed: Final = proxy.request("GET", "/v2/guardrails/list", key=key)
    submissions: Final = proxy.request("GET", "/guardrails/submissions", key=key, params={"search": name})
    one: Final = proxy.request("GET", f"/guardrails/submissions/{guardrail_id}", key=key)
    details: Final = proxy.request("GET", f"/guardrails/{guardrail_id}/info", key=key)
    short: Final = proxy.request("GET", f"/guardrails/{guardrail_id}", key=key)
    assert details.status_code == short.status_code
    if details.status_code == 200:
        assert details.json() == short.json()
    return (
        (listed.status_code, [each for each in listed.json()["guardrails"] if each["guardrail_id"] == guardrail_id]),
        (submissions.status_code, submissions.json()["submissions"]),
        (one.status_code, one.json()),
        (details.status_code, details.json() if details.status_code == 200 else None),
    )


def test_guardrail_read_shows_another_teams_guardrail_without_its_settings(
    scenario: Scenario, two_proxies: tuple[Gateway, ...]
) -> None:
    first, second = two_proxies
    secret: Final = f"zqmarker{uuid.uuid4().hex}"
    user_id: Final = scenario.user(user_role="internal_user")
    key: Final = signed_in(first, scenario, user_id)
    scenario.cleanups.callback(write_rows, UNASSIGN, (user_id,))
    guardrail_id, name = _submit(scenario, first, secret)
    approved: Final = first.request("POST", f"/guardrails/submissions/{guardrail_id}/approve")
    assert approved.status_code == 200, approved.text

    nothing: Final = _answers(second, key, guardrail_id, name)
    assert [status for status, _ in nothing] == [200, 200, 403, 401]
    assert (nothing[0][1], nothing[1][1]) == ([], [])

    for permission in OPENS_NOTHING:
        _give(scenario, user_id, permission)
        assert (permission, _answers(second, key, guardrail_id, name)) == (permission, nothing)
        write_rows(UNASSIGN, (user_id,))

    for permission, opened in zip(OPENS_THE_READS, ([200, 200, 403, 200], [200, 200, 200, 401]), strict=True):
        _give(scenario, user_id, permission)
        answers: Final = _answers(second, key, guardrail_id, name)
        assert (permission, [status for status, _ in answers]) == (permission, opened)
        assert [bool(answers[0][1]), bool(answers[1][1])] == [each == permission for each in OPENS_THE_READS]
        write_rows(UNASSIGN, (user_id,))

    _give(scenario, user_id, *OPENS_THE_READS)
    listed, submissions, one, details = _answers(second, key, guardrail_id, name)
    assert [status for status, _ in (listed, submissions, one, details)] == [200, 200, 200, 200]
    assert secret not in str((listed, submissions, one, details))
    assert [each["guardrail_name"] for each in listed[1]] == [name]
    picked: Final = second.request("GET", "/v2/guardrails/list", key=key, params={"usable_only": "true"})
    assert [each for each in picked.json()["guardrails"] if each["guardrail_id"] == guardrail_id] == []
    assert one[1] == submissions[1][0]
    assert one[1]["litellm_params"] == {
        "guardrail": "generic_guardrail_api",
        "mode": "pre_call",
    }
    assert one[1]["guardrail_info"] == {"description": f"about {name}", "team_guardrail": True}
    assert details[1]["litellm_params"] == one[1]["litellm_params"]
    found: Final = second.request("GET", "/guardrails/submissions", key=key, params={"search": secret})
    assert found.json()["submissions"] == []

    write_rows(UNASSIGN, (user_id,))
    assert _answers(first, key, guardrail_id, name) == nothing
    write_rows(ASSIGN, (user_id, template_role(scenario, "MCP Admin"), "admin"))
    assert _answers(second, key, guardrail_id, name) == nothing


def test_the_same_persons_ordinary_key_gets_nothing_from_a_role(
    scenario: Scenario, two_proxies: tuple[Gateway, ...]
) -> None:
    first, second = two_proxies
    user_id: Final = scenario.user(user_role="internal_user")
    ordinary: Final = scenario.key(user_id=user_id)
    scenario.cleanups.callback(write_rows, UNASSIGN, (user_id,))
    guardrail_id, name = _submit(scenario, first, f"zqmarker{uuid.uuid4().hex}")
    before: Final = _answers(second, ordinary, guardrail_id, name)

    _give(scenario, user_id, "guardrail.read", "guardrail.submission.read", "guardrail.submission.approve")
    assert _answers(second, ordinary, guardrail_id, name) == before
    assert [status for status, _ in before] == [200, 200, 403, 401]
    signed: Final = _answers(second, signed_in(first, scenario, user_id), guardrail_id, name)
    assert [status for status, _ in signed] == [200, 200, 200, 404]  # details are for guardrails in use


def test_a_reviewer_who_reads_sees_the_address_until_the_submission_is_decided(
    scenario: Scenario, two_proxies: tuple[Gateway, ...]
) -> None:
    first, second = two_proxies
    secret: Final = f"zqmarker{uuid.uuid4().hex}"
    user_id: Final = scenario.user(user_role="internal_user")
    key: Final = signed_in(first, scenario, user_id)
    scenario.cleanups.callback(write_rows, UNASSIGN, (user_id,))
    guardrail_id, _ = _submit(scenario, first, secret)
    _give(scenario, user_id, "guardrail.read", "guardrail.submission.read", "guardrail.submission.approve")

    waiting: Final = second.request("GET", f"/guardrails/submissions/{guardrail_id}", key=key).json()
    assert "api_base" not in waiting["litellm_params"]
    assert "headers" not in waiting["litellm_params"]
    assert f"{secret}-key" not in str(waiting)

    decided: Final = first.request("POST", f"/guardrails/submissions/{guardrail_id}/reject")
    assert decided.status_code == 200, decided.text
    after: Final = second.request("GET", f"/guardrails/submissions/{guardrail_id}", key=key)
    assert secret not in after.text


def test_a_limited_key_that_already_reaches_the_details_gets_mains_answer(
    scenario: Scenario, two_proxies: tuple[Gateway, ...]
) -> None:
    first, second = two_proxies
    user_id: Final = scenario.user(user_role="internal_user")
    limited: Final = scenario.key(user_id=user_id, allowed_routes=["llm_api_routes"])
    scenario.cleanups.callback(write_rows, UNASSIGN, (user_id,))
    guardrail_id, name = _submit(scenario, first, f"zqmarker{uuid.uuid4().hex}")
    path: Final = f"/guardrails/{guardrail_id}/info"
    before: Final = second.request("GET", path, key=limited)

    write_rows(ASSIGN, (user_id, template_role(scenario, "MCP Admin"), "admin"))
    _give(scenario, user_id, "guardrail.read")
    after: Final = second.request("GET", path, key=limited)
    assert (before.status_code, after.status_code, after.json()) == (403, 403, before.json())


def test_a_role_changes_nothing_while_roles_are_off(scenario: Scenario, gateway: Gateway) -> None:
    user_id: Final = scenario.user(user_role="internal_user")
    key: Final = signed_in(gateway, scenario, user_id)
    scenario.cleanups.callback(write_rows, UNASSIGN, (user_id,))
    guardrail_id, name = _submit(scenario, gateway, f"zqmarker{uuid.uuid4().hex}")
    before: Final = _answers(gateway, key, guardrail_id, name)

    plain: Final = gateway.request("GET", "/v2/guardrails/list", key=key)
    _give(scenario, user_id, "guardrail.read", "guardrail.submission.read", "guardrail.submission.approve")
    assert _answers(gateway, key, guardrail_id, name) == before
    for value in ("true", "false"):
        asked = gateway.request("GET", "/v2/guardrails/list", key=key, params={"usable_only": value})
        assert (asked.status_code, asked.json()) == (plain.status_code, plain.json())
    assert [status for status, _ in before] == [200, 200, 403, 401]
