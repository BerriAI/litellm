"""What the four guardrail write permissions open, on two proxies sharing one database."""

import os
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final

import httpx2 as httpx
import psycopg
import pytest
import yaml
from integration._support.client import Gateway, Scenario, eventually
from integration._support.database import read_rows, write_rows
from integration._support.process import OwnedState, owned_proxy
from integration._support.sign_in import signed_in
from integration._support.roles import roles_on

ASSIGN: Final = 'INSERT INTO "LiteLLM_RoleAssignment" (user_id, role_id, assigned_by) VALUES (%s, %s, %s)'
UNASSIGN: Final = 'DELETE FROM "LiteLLM_RoleAssignment" WHERE user_id = %s'
CREATE_ROLE: Final = (
    'INSERT INTO "LiteLLM_Role" (role_id, name, permissions, created_by, updated_by) VALUES (%s, %s, %s, %s, %s)'
)
DELETE_ROLE: Final = 'DELETE FROM "LiteLLM_Role" WHERE role_id = %s'
from litellm.proxy.guardrails.guardrail_registry import decrypt_guardrail_litellm_params

STORED: Final = 'SELECT status, litellm_params, guardrail_info FROM "LiteLLM_GuardrailsTable" WHERE guardrail_id = %s'
LOCK_ROW: Final = 'SELECT 1 FROM "LiteLLM_GuardrailsTable" WHERE guardrail_id = %s FOR UPDATE'
WAITING: Final = (
    "SELECT pid FROM pg_stat_activity WHERE datname = current_database() AND wait_event_type = 'Lock' "
    "AND strpos(query, 'LiteLLM_GuardrailsTable') > 0"
)
ADMIN_ONLY: Final = {"detail": {"error": "Only a proxy admin can do this. No role includes it."}}
FILTER: Final = {"guardrail": "litellm_content_filter", "mode": "pre_call"}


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


@pytest.fixture(scope="module")
def every_team_proxy(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("every-team")
    shipped: Final = yaml.safe_load((Path(__file__).parents[1] / "proxy_config.yaml").read_text())
    settings: Final = {**shipped.get("general_settings", {}), "team_guardrails_apply_to_all_teams": True}
    config: Final = directory / "config.yaml"
    config.write_text(yaml.safe_dump({**shipped, "general_settings": settings}))
    with owned_proxy(
        session_gateway, directory, {}, config=roles_on(directory, config), state=OwnedState.SHARED_WITH_WORKER
    ) as owned:
        yield owned


def _person(scenario: Scenario, proxy: Gateway, *permissions: str) -> tuple[str, str]:
    user_id: Final = scenario.user(user_role="internal_user")
    role_id: Final = f"custom-{uuid.uuid4().hex}"
    write_rows(CREATE_ROLE, (role_id, role_id, list(permissions), "admin", "admin"))
    scenario.cleanups.callback(write_rows, DELETE_ROLE, (role_id,))
    scenario.cleanups.callback(write_rows, UNASSIGN, (user_id,))
    write_rows(ASSIGN, (user_id, role_id, "admin"))
    return user_id, signed_in(proxy, scenario, user_id)


def _name() -> str:
    return f"role-{uuid.uuid4().hex[:10]}"


def _create(scenario: Scenario, proxy: Gateway, key: str | None = None, **params: object) -> httpx.Response:
    body: Final = {
        "guardrail": {
            "guardrail_name": _name(),
            "litellm_params": {**FILTER, **params},
            "guardrail_info": {"description": "d", "note": "zqnote"},
        }
    }
    response: Final = proxy.request("POST", "/guardrails", body, key=key)
    if response.status_code == 200:
        scenario.cleanups.callback(proxy.request, "DELETE", f"/guardrails/{response.json()['guardrail_id']}")
    return response


def _submit(scenario: Scenario, proxy: Gateway, team_id: str, key: str) -> str:
    response: Final = proxy.request(
        "POST",
        "/guardrails/register",
        {
            "guardrail_name": _name(),
            "team_id": team_id,
            "litellm_params": {
                "guardrail": "generic_guardrail_api",
                "mode": "pre_call",
                "api_base": "https://example.com/zqaddress",
                "api_key": "zqcredential",
            },
        },
        key=key,
    )
    assert response.status_code == 200, response.text
    guardrail_id: Final = response.json()["guardrail_id"]
    scenario.cleanups.callback(proxy.request, "DELETE", f"/guardrails/{guardrail_id}")
    return guardrail_id


def _add_member(proxy: Gateway, body: dict[str, object]) -> None:
    response: Final = proxy.request("POST", "/team/member_add", body)
    assert response.status_code == 200, response.text


def _seen_at(proxy: Gateway, key: str | None, guardrail_id: str) -> str:
    response: Final = proxy.request("GET", f"/guardrails/submissions/{guardrail_id}", key=key)
    assert response.status_code == 200, response.text
    return response.json()["updated_at"]


def _row(guardrail_id: str) -> dict[str, object]:
    (row,) = read_rows(STORED, (guardrail_id,))
    return dict(row)


def _together(
    database_url: str, guardrail_id: str, requests: tuple[Callable[[], httpx.Response], ...]
) -> list[httpx.Response]:
    """Every request reads the row, then waits on it, so they all try to save what each read before any saved."""
    with psycopg.connect(database_url) as other_session, ThreadPoolExecutor(len(requests)) as pool:
        other_session.execute(LOCK_ROW, (guardrail_id,))
        sent: Final = [pool.submit(request) for request in requests]
        assert eventually(lambda: len(read_rows(WAITING, ())), lambda waiting: waiting == len(requests)) == len(
            requests
        )
        other_session.rollback()
        return [each.result() for each in sent]


def _attempts(proxy: Gateway, key: str, guardrail_id: str, submission_id: str) -> tuple[int, ...]:
    """One try at each write route."""
    return (
        proxy.request(
            "POST", "/guardrails", {"guardrail": {"guardrail_name": _name(), "litellm_params": FILTER}}, key=key
        ).status_code,
        proxy.request(
            "PATCH", f"/guardrails/{guardrail_id}", {"litellm_params": {"default_on": False}}, key=key
        ).status_code,
        proxy.request("POST", f"/guardrails/submissions/{submission_id}/approve", key=key).status_code,
        proxy.request("POST", f"/guardrails/submissions/{submission_id}/reject", key=key).status_code,
        proxy.request("PUT", f"/guardrails/{guardrail_id}", {"guardrail": {}}, key=key).status_code,
        proxy.request("DELETE", f"/guardrails/{guardrail_id}", key=key).status_code,
    )


def test_no_other_permission_opens_a_write_and_a_removed_role_stops_on_the_other_proxy(
    scenario: Scenario, two_proxies: tuple[Gateway, ...]
) -> None:
    first, second = two_proxies
    guardrail_id: Final = _create(scenario, first).json()["guardrail_id"]
    team_id: Final = scenario.team()
    submission_id: Final = _submit(scenario, first, team_id, scenario.key(team_id=team_id))
    others: Final = (
        "guardrail.read",
        "guardrail.test",
        "guardrail.submission.read",
        "mcp.server.read",
        "mcp.submission.approve",
    )
    _, key = _person(scenario, first, *others)
    refused: Final = _attempts(second, key, guardrail_id, submission_id)
    assert all(status in (401, 403, 422) for status in refused), refused

    user_id, writer = _person(scenario, first, "guardrail.update")
    change: Final = {"litellm_params": {"default_on": False}}
    assert first.request("PATCH", f"/guardrails/{guardrail_id}", change, key=writer).status_code == 200
    write_rows(UNASSIGN, (user_id,))
    after: Final = second.request("PATCH", f"/guardrails/{guardrail_id}", change, key=writer)
    assert after.status_code in (401, 403), after.text


def test_the_same_persons_ordinary_key_gets_nothing_from_a_role(
    scenario: Scenario, two_proxies: tuple[Gateway, ...]
) -> None:
    first, second = two_proxies
    guardrail_id: Final = _create(scenario, first).json()["guardrail_id"]
    team_id: Final = scenario.team()
    submission_id: Final = _submit(scenario, first, team_id, scenario.key(team_id=team_id))
    review: Final = ("guardrail.submission.read", "guardrail.submission.approve")
    writes: Final = ("guardrail.create", "guardrail.update", "guardrail.delete", *review)
    user_id, signed = _person(scenario, first, *writes)
    ordinary: Final = scenario.key(user_id=user_id)

    refused: Final = _attempts(second, ordinary, guardrail_id, submission_id)
    assert all(status in (401, 403, 422) for status in refused), refused
    assert _row(submission_id)["status"] == "pending_review"
    change: Final = {"litellm_params": {"default_on": False}}
    assert second.request("PATCH", f"/guardrails/{guardrail_id}", change, key=signed).status_code == 200


def test_a_role_creates_changes_and_deletes_only_what_runs_inside_the_gateway(
    scenario: Scenario, two_proxies: tuple[Gateway, ...]
) -> None:
    first, second = two_proxies
    _, key = _person(scenario, first, "guardrail.create", "guardrail.update", "guardrail.delete")
    outside: Final = _create(scenario, first, key, api_base="https://example.com")
    assert (outside.status_code, "Only a proxy admin" in outside.text) == (403, True), outside.text

    created: Final = _create(scenario, first, key, blocked_words=[{"keyword": "zqword", "action": "BLOCK"}])
    assert created.status_code == 200, created.text
    guardrail_id: Final = created.json()["guardrail_id"]
    assert "zqword" not in created.text and "zqnote" not in created.text

    changed: Final = second.request(
        "PATCH",
        f"/guardrails/{guardrail_id}",
        {"litellm_params": {"default_on": True}, "guardrail_info": {"description": "new"}},
        key=key,
    )
    assert changed.status_code == 200, changed.text
    assert "zqword" not in changed.text and "zqnote" not in changed.text
    assert _row(guardrail_id)["guardrail_info"] == {"description": "new", "note": "zqnote"}

    renamed: Final = second.request("PATCH", f"/guardrails/{guardrail_id}", {"guardrail_name": _name()}, key=key)
    assert renamed.status_code == 403, renamed.text
    assert second.request("DELETE", f"/guardrails/{guardrail_id}", key=key).status_code == 200
    assert read_rows(STORED, (guardrail_id,)) == []


def test_a_change_the_gateway_cannot_load_is_undone_and_not_explained(
    scenario: Scenario, two_proxies: tuple[Gateway, ...]
) -> None:
    first, _ = two_proxies
    _, key = _person(scenario, first, "guardrail.update")
    guardrail_id: Final = _create(scenario, first).json()["guardrail_id"]
    before: Final = _row(guardrail_id)
    refused: Final = first.request(
        "PATCH", f"/guardrails/{guardrail_id}", {"litellm_params": {"logging_only_scope": "input"}}, key=key
    )
    assert refused.status_code == 422, refused.text
    assert refused.json() == {"detail": "Invalid guardrail configuration, update rejected: a proxy admin can see why"}
    assert _row(guardrail_id)["litellm_params"] == before["litellm_params"]


def test_of_two_changes_made_at_once_one_is_refused(scenario: Scenario, two_proxies: tuple[Gateway, ...]) -> None:
    _, key = _person(scenario, two_proxies[0], "guardrail.update")
    guardrail_id: Final = _create(scenario, two_proxies[0]).json()["guardrail_id"]
    settings: Final = ("default_on", "mask_request_content")
    answers: Final = _together(
        os.environ["DATABASE_URL"],
        guardrail_id,
        tuple(
            lambda proxy=proxy, setting=setting: proxy.request(
                "PATCH", f"/guardrails/{guardrail_id}", {"litellm_params": {setting: True}}, key=key
            )
            for proxy, setting in zip(two_proxies, settings)
        ),
    )
    assert sorted(each.status_code for each in answers) == [200, 409], [each.text for each in answers]
    stored: Final = _row(guardrail_id)["litellm_params"]
    assert [bool(stored.get(setting)) for setting in settings] == [each.status_code == 200 for each in answers]


def test_of_an_approval_and_a_rejection_made_at_once_one_is_refused(
    scenario: Scenario, two_proxies: tuple[Gateway, ...]
) -> None:
    first, _ = two_proxies
    _, key = _person(scenario, first, "guardrail.submission.approve", "guardrail.submission.read")
    team_id: Final = scenario.team()
    submitter_id, submitter = _person(scenario, first)
    _add_member(first, {"team_id": team_id, "member": {"role": "user", "user_id": submitter_id}})
    guardrail_id: Final = _submit(scenario, first, team_id, submitter)
    seen: Final = {"expected_updated_at": _seen_at(first, key, guardrail_id)}
    decisions: Final = ("approve", "reject")
    answers: Final = _together(
        os.environ["DATABASE_URL"],
        guardrail_id,
        tuple(
            lambda proxy=proxy, decision=decision: proxy.request(
                "POST", f"/guardrails/submissions/{guardrail_id}/{decision}", key=key, params=seen
            )
            for proxy, decision in zip(two_proxies, decisions)
        ),
    )
    assert sorted(each.status_code for each in answers) == [200, 409], [each.text for each in answers]
    (winner,) = [each.json()["status"] for each in answers if each.status_code == 200]
    assert _row(guardrail_id)["status"] == winner


def test_a_reviewer_decides_other_peoples_submissions_as_they_saw_them(
    scenario: Scenario, two_proxies: tuple[Gateway, ...]
) -> None:
    first, second = two_proxies
    team_id: Final = scenario.team()
    member_id, member = _person(scenario, first, "guardrail.submission.approve", "guardrail.submission.read")
    _add_member(first, {"team_id": team_id, "member": {"role": "user", "user_id": member_id}})
    submitter_id, submitter = _person(scenario, first, "guardrail.submission.approve", "guardrail.submission.read")
    _add_member(first, {"team_id": team_id, "member": {"role": "user", "user_id": submitter_id}})
    guardrail_id: Final = _submit(scenario, first, team_id, submitter)
    seen: Final = {"expected_updated_at": _seen_at(first, None, guardrail_id)}

    def decide(key: str, decision: str, params: dict[str, str] | None) -> httpx.Response:
        return second.request("POST", f"/guardrails/submissions/{guardrail_id}/{decision}", key=key, params=params)

    for own in (submitter, member):
        for decision in ("approve", "reject"):
            assert decide(own, decision, seen).status_code == 403
    _, outsider = _person(scenario, first, "guardrail.submission.approve", "guardrail.submission.read")
    assert decide(outsider, "approve", None).status_code == 409
    assert decide(outsider, "approve", {"expected_updated_at": "2020-01-01T00:00:00Z"}).status_code == 409
    assert _row(guardrail_id)["status"] == "pending_review"

    approved: Final = decide(outsider, "approve", {"expected_updated_at": _seen_at(second, outsider, guardrail_id)})
    assert approved.status_code == 200, approved.text
    assert "zqaddress" not in approved.text and "zqcredential" not in approved.text
    assert _row(guardrail_id)["status"] == "active"


KINDS: Final = (
    {"guardrail": "litellm_content_filter", "blocked_words": [{"keyword": "zqword", "action": "BLOCK"}]},
    {"guardrail": "tool_permission", "rules": [{"id": "r", "tool_name": "zqtool", "decision": "deny"}]},
    {"guardrail": "block_code_execution", "blocked_languages": ["python"]},
    {"guardrail": "generic_guardrail_api", "api_base": "https://example.com/zqaddress", "api_key": "zqcredential"},
)


def _opened(guardrail_id: str) -> dict[str, object]:
    """The stored row with its secrets readable: each save encrypts them afresh."""
    row: Final = _row(guardrail_id)
    return {**row, "litellm_params": decrypt_guardrail_litellm_params(row["litellm_params"])}


@pytest.mark.parametrize("kind", KINDS, ids=[str(kind["guardrail"]) for kind in KINDS])
def test_what_a_role_reads_can_be_sent_back_and_only_the_edit_is_saved(
    scenario: Scenario, two_proxies: tuple[Gateway, ...], kind: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", os.environ.get("LITELLM_SALT_KEY", "sk-integration-salt"))
    first, second = two_proxies
    _, key = _person(scenario, first, "guardrail.read", "guardrail.update")
    created: Final = _create(
        scenario, first, violation_message_template="zqtemplate", severity_threshold="high", default_on=False, **kind
    )
    assert created.status_code == 200, created.text
    guardrail_id: Final = created.json()["guardrail_id"]
    path: Final = f"/guardrails/{guardrail_id}"
    assert first.request("PATCH", path, {}).status_code == 200
    before: Final = _opened(guardrail_id)

    def read(route: str) -> dict[str, object]:
        method, target = ("PATCH", path) if route == "PATCH" else ("GET", route)
        response: Final = second.request(method, target, {} if method == "PATCH" else None, key=key)
        assert response.status_code == 200, response.text
        body: Final = response.json()
        if "guardrails" not in body:
            return body
        return next(each for each in body["guardrails"] if each["guardrail_id"] == guardrail_id)

    for route in (path, f"{path}/info", "PATCH"):
        seen: Final = read(route)
        assert "zq" not in str(seen["litellm_params"]), route
        same: Final = second.request("PATCH", path, seen, key=key)
        assert same.status_code == 200, (route, same.text)
        assert _opened(guardrail_id) == before, route

    last: Final = read(path)
    edited: Final = second.request(
        "PATCH", path, {**last, "litellm_params": {**last["litellm_params"], "default_on": True}}, key=key
    )
    assert edited.status_code == 200, edited.text
    after: Final = _opened(guardrail_id)
    assert after["litellm_params"] == {**before["litellm_params"], "default_on": True}
    assert (after["status"], after["guardrail_info"]) == (before["status"], before["guardrail_info"])


def test_a_role_cannot_approve_a_submission_with_a_setting_it_is_not_shown(
    scenario: Scenario, two_proxies: tuple[Gateway, ...]
) -> None:
    first, second = two_proxies
    _, key = _person(scenario, first, "guardrail.submission.approve", "guardrail.submission.read")
    team_id: Final = scenario.team()
    submitter_id, submitter = _person(scenario, first)
    _add_member(first, {"team_id": team_id, "member": {"role": "user", "user_id": submitter_id}})
    submitted: Final = first.request(
        "POST",
        "/guardrails/register",
        {
            "guardrail_name": _name(),
            "team_id": team_id,
            "litellm_params": {
                "guardrail": "generic_guardrail_api",
                "mode": "pre_call",
                "api_base": "https://example.com/zqaddress",
                "extra_headers": ["x-custom-auth"],
            },
        },
        key=submitter,
    )
    assert submitted.status_code == 200, submitted.text
    guardrail_id: Final = submitted.json()["guardrail_id"]
    scenario.cleanups.callback(first.request, "DELETE", f"/guardrails/{guardrail_id}")
    seen: Final = {"expected_updated_at": _seen_at(first, key, guardrail_id)}
    path: Final = f"/guardrails/submissions/{guardrail_id}"

    refused: Final = second.request("POST", f"{path}/approve", key=key, params=seen)
    assert refused.status_code == 403, refused.text
    assert _row(guardrail_id)["status"] == "pending_review"
    rejected: Final = second.request("POST", f"{path}/reject", key=key, params=seen)
    assert rejected.status_code == 200, rejected.text
    assert _row(guardrail_id)["status"] == "rejected"


def test_with_team_guardrails_run_for_every_team_only_a_proxy_admin_approves(
    scenario: Scenario, every_team_proxy: Gateway
) -> None:
    team_id: Final = scenario.team()
    submitter_id, submitter = _person(scenario, every_team_proxy)
    _add_member(every_team_proxy, {"team_id": team_id, "member": {"role": "user", "user_id": submitter_id}})
    guardrail_id: Final = _submit(scenario, every_team_proxy, team_id, submitter)
    _, reviewer = _person(scenario, every_team_proxy, "guardrail.submission.approve", "guardrail.submission.read")
    seen: Final = {"expected_updated_at": _seen_at(every_team_proxy, reviewer, guardrail_id)}
    path: Final = f"/guardrails/submissions/{guardrail_id}"

    approved: Final = every_team_proxy.request("POST", f"{path}/approve", key=reviewer, params=seen)
    assert (approved.status_code, approved.json()) == (403, ADMIN_ONLY), approved.text
    assert _row(guardrail_id)["status"] == "pending_review"

    rejected: Final = every_team_proxy.request("POST", f"{path}/reject", key=reviewer, params=seen)
    assert rejected.status_code == 200, rejected.text
    assert _row(guardrail_id)["status"] == "rejected"
