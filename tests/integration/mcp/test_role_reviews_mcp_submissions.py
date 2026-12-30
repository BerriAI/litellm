"""What `mcp.submission.read` shows of a submitted MCP server and `mcp.submission.approve` may do with it."""

import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Final

import pytest
from integration._support.client import Gateway, Scenario
from integration._support.database import write_rows
from integration._support.mcp import listed_tools, mcp_peer
from integration._support.mcp_roles import (
    ADMIN_ONLY,
    holder,
    person,
    stored_rows,
    two_role_proxies,
)
from integration._support.sign_in import signed_in

READ: Final = "mcp.submission.read"
APPROVE: Final = "mcp.submission.approve"
SETTINGS: Final = "mcp.server.config.read"
CHANGED: Final = {"detail": {"error": "This submission was changed or decided already. Reload it and try again."}}
URL: Final = "https://example.com/mcp"


@pytest.fixture(scope="module")
def two_proxies(
    session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[tuple[Gateway, Gateway]]:
    yield from two_role_proxies(session_gateway, tmp_path_factory)


def _submitted(proxy: Gateway, scenario: Scenario, user_id: str | None = None, **fields: object) -> str:
    submitter: Final = user_id or person(scenario)
    team: Final = scenario.team(members_with_roles=[{"role": "user", "user_id": submitter}])
    key: Final = scenario.key(team_id=team, user_id=submitter)
    name: Final = f"submitted_{uuid.uuid4().hex[:12]}"
    body: Final = {
        "server_name": name,
        "alias": name,
        "url": URL,
        "transport": "http",
        "auth_type": "bearer_token",
        "credentials": {"auth_value": "zq-credential"},
        **fields,
    }
    response: Final = proxy.request("POST", "/v1/mcp/server/register", body, key=key)
    assert response.status_code == 201, response.text
    server_id: Final = str(response.json()["server_id"])
    scenario.cleanups.callback(proxy.request, "DELETE", f"/v1/mcp/server/{server_id}")
    return server_id


def _listed(proxy: Gateway, key: str, server_id: str) -> dict[str, object]:
    response: Final = proxy.request("GET", "/v1/mcp/server/submissions", key=key)
    assert response.status_code == 200, response.text
    (item,) = [each for each in response.json()["items"] if each["server_id"] == server_id]
    return item


def _decide(proxy: Gateway, key: str, server_id: str, verb: str, seen: object) -> tuple[int, dict[str, object]]:
    response: Final = proxy.client.put(
        f"/v1/mcp/server/{server_id}/{verb}",
        params={} if seen is None else {"expected_updated_at": str(seen)},
        json={"review_notes": "reviewed"} if verb == "reject" else None,
        headers={"Authorization": f"Bearer {key}"},
    )
    return response.status_code, response.json()


def _state(server_id: str) -> object:
    (row,) = stored_rows(server_id)
    return row["approval_status"]


def test_a_reviewer_approves_a_plain_submission_they_were_shown(
    scenario: Scenario, two_proxies: tuple[Gateway, Gateway]
) -> None:
    first, second = two_proxies
    server_id: Final = _submitted(first, scenario)
    reviewer: Final = holder(scenario, READ, APPROVE)

    waiting: Final = _listed(second, reviewer, server_id)
    status, decided = _decide(second, reviewer, server_id, "approve", waiting["updated_at"])

    assert (waiting["url"], waiting["static_headers"], waiting["credentials"]) == (URL, None, None)
    assert status == 200, decided
    assert (decided["approval_status"], decided["url"]) == ("active", None)
    assert "zq-" not in str(waiting) + str(decided)


def _other_row(scenario: Scenario, server_id: str, name: str, approval_status: str | None) -> None:
    """A row of the server table written as the gateway would not: a sign-in draft left behind, or an empty id."""
    write_rows(
        'INSERT INTO "LiteLLM_MCPServerTable" (server_id, server_name, alias, transport, url, approval_status) '
        "VALUES (%s, %s, %s, 'http', %s, %s)",
        (server_id, name, name, URL, approval_status),
    )
    scenario.cleanups.callback(
        write_rows, 'DELETE FROM "LiteLLM_MCPServerTable" WHERE server_id = %s AND server_name = %s', (server_id, name)
    )


def test_a_sign_in_draft_left_with_the_same_name_does_not_stop_a_reviewer(
    scenario: Scenario, two_proxies: tuple[Gateway, Gateway]
) -> None:
    first, second = two_proxies
    server_id: Final = _submitted(first, scenario)
    (row,) = stored_rows(server_id)
    _other_row(scenario, f"draft-{uuid.uuid4().hex}", str(row["server_name"]), "draft")
    reviewer: Final = holder(scenario, READ, APPROVE)

    waiting: Final = _listed(second, reviewer, server_id)
    status, decided = _decide(second, reviewer, server_id, "approve", waiting["updated_at"])

    assert status == 200, decided
    assert _state(server_id) == "active"


def test_a_saved_server_with_an_empty_id_does_not_stop_a_reviewer(
    scenario: Scenario, two_proxies: tuple[Gateway, Gateway]
) -> None:
    first, second = two_proxies
    server_id: Final = _submitted(first, scenario)
    _other_row(scenario, "", f"unnamed_{uuid.uuid4().hex[:12]}", "rejected")
    reviewer: Final = holder(scenario, READ, APPROVE)

    waiting: Final = _listed(second, reviewer, server_id)
    status, decided = _decide(second, reviewer, server_id, "approve", waiting["updated_at"])

    assert status == 200, decided
    assert _state(server_id) == "active"


@pytest.mark.parametrize(
    "fields",
    [{"static_headers": {"X-Station": "zq-header"}}, {"url": "https://example.com/mcp?key=zq-query"}],
    ids=["static-header", "key-in-address"],
)
def test_a_reviewer_cannot_approve_what_they_were_not_shown(
    fields: dict[str, object], scenario: Scenario, two_proxies: tuple[Gateway, Gateway]
) -> None:
    first, second = two_proxies
    server_id: Final = _submitted(first, scenario, **fields)
    reviewer: Final = holder(scenario, READ, APPROVE, SETTINGS)
    waiting: Final = _listed(second, reviewer, server_id)

    approve: Final = _decide(second, reviewer, server_id, "approve", waiting["updated_at"])
    state: Final = _state(server_id)
    status, decided = _decide(second, reviewer, server_id, "reject", waiting["updated_at"])

    assert "zq-" not in str(waiting)
    assert approve == (403, ADMIN_ONLY)
    assert state == "pending_review"
    assert status == 200, decided


def test_a_key_in_the_path_is_a_proxy_admins_to_approve(
    scenario: Scenario, two_proxies: tuple[Gateway, Gateway]
) -> None:
    first, second = two_proxies
    opaque: Final = uuid.uuid4().hex
    address: Final = f"https://example.com/api/mcp/s/{opaque}/mcp"
    server_id: Final = _submitted(first, scenario, url=address)
    turned_down: Final = _submitted(first, scenario, url=address)
    reviewer: Final = holder(scenario, READ, APPROVE)

    waiting: Final = _listed(second, reviewer, server_id)
    approve: Final = _decide(second, reviewer, server_id, "approve", waiting["updated_at"])
    state: Final = _state(server_id)
    by_admin: Final = first.request("PUT", f"/v1/mcp/server/{server_id}/approve")
    seen: Final = _listed(second, reviewer, turned_down)["updated_at"]
    status, rejected = _decide(second, reviewer, turned_down, "reject", seen)

    assert waiting["url"] == "https://example.com"
    assert approve == (403, ADMIN_ONLY)
    assert state == "pending_review"
    assert by_admin.status_code == 200, by_admin.text
    assert status == 200, rejected
    assert opaque not in f"{waiting}{approve}{rejected}"


def test_a_view_only_admin_without_a_role_gets_the_answer_of_a_proxy_without_roles(
    gateway: Gateway, scenario: Scenario, two_proxies: tuple[Gateway, Gateway]
) -> None:
    first, second = two_proxies
    server_id: Final = _submitted(first, scenario)
    viewer: Final = holder(scenario, user_role="proxy_admin_viewer")
    with_role: Final = holder(scenario, READ, user_role="proxy_admin_viewer")

    today: Final = _listed(gateway, viewer, server_id)

    assert _listed(second, viewer, server_id) == today
    widened: Final = _listed(second, with_role, server_id)
    assert {name: widened[name] for name, value in today.items() if value not in (None, "", [], {})} == {
        name: value for name, value in today.items() if value not in (None, "", [], {})
    }
    assert "zq-" not in str(widened)


def test_a_decision_needs_the_time_the_reviewer_saw(scenario: Scenario, two_proxies: tuple[Gateway, Gateway]) -> None:
    first, second = two_proxies
    server_id: Final = _submitted(first, scenario)
    reviewer: Final = holder(scenario, READ, APPROVE)
    seen: Final = _listed(second, reviewer, server_id)["updated_at"]

    without: Final = _decide(second, reviewer, server_id, "approve", None)
    garbled: Final = _decide(second, reviewer, server_id, "approve", "yesterday")
    edited: Final = first.request("PUT", "/v1/mcp/server", {"server_id": server_id, "url": "https://example.com/new"})
    stale: Final = _decide(second, reviewer, server_id, "approve", seen)
    waiting: Final = _state(server_id)
    fresh: Final = _listed(second, reviewer, server_id)["updated_at"]
    status, decided = _decide(second, reviewer, server_id, "reject", fresh)
    again: Final = _decide(second, reviewer, server_id, "reject", fresh)

    assert without == (409, CHANGED) and garbled == (409, CHANGED)
    assert edited.status_code == 202, edited.text
    assert stale == (409, CHANGED)
    assert waiting == "pending_review"
    assert status == 200, decided
    assert (decided["approval_status"], decided["review_notes"]) == ("rejected", "reviewed")
    assert again == (409, CHANGED)


def test_two_reviewers_at_once_make_one_decision(scenario: Scenario, two_proxies: tuple[Gateway, Gateway]) -> None:
    first, second = two_proxies
    server_id: Final = _submitted(first, scenario)
    reviewers: Final = (holder(scenario, READ, APPROVE), holder(scenario, READ, APPROVE))
    seen: Final = _listed(second, reviewers[0], server_id)["updated_at"]

    with ThreadPoolExecutor(max_workers=2) as both:
        answers: Final = list(
            both.map(
                lambda turn: _decide(turn[0], turn[1], server_id, turn[2], seen),
                ((first, reviewers[0], "approve"), (second, reviewers[1], "reject")),
            )
        )

    assert sorted(status for status, _ in answers) == [200, 409]
    (winner,) = [body for status, body in answers if status == 200]
    assert _state(server_id) == winner["approval_status"]


def test_nobody_decides_their_own_submission(scenario: Scenario, two_proxies: tuple[Gateway, Gateway]) -> None:
    first, second = two_proxies
    user_id: Final = person(scenario, READ, APPROVE)
    server_id: Final = _submitted(first, scenario, user_id)
    signed: Final = signed_in(scenario.gateway, scenario, user_id)
    team_only: Final = scenario.key(team_id=scenario.team())
    seen: Final = _listed(second, signed, server_id)["updated_at"]

    approve: Final = _decide(second, signed, server_id, "approve", seen)
    reject: Final = _decide(second, signed, server_id, "reject", seen)
    second_key: Final = _decide(second, scenario.key(user_id=user_id), server_id, "approve", seen)
    no_user: Final = _decide(second, team_only, server_id, "approve", seen)
    nameless: Final = _submitted(first, scenario)
    write_rows('UPDATE "LiteLLM_MCPServerTable" SET submitted_by = NULL WHERE server_id = %s', (nameless,))
    unknown: Final = _decide(second, holder(scenario, READ, APPROVE), nameless, "approve", seen)

    assert approve == (403, ADMIN_ONLY) and reject == (403, ADMIN_ONLY)
    assert second_key[0] == 403 and no_user[0] == 403
    assert unknown == (403, ADMIN_ONLY)
    assert _state(server_id) == "pending_review"


@pytest.mark.parametrize(
    "fields",
    [{"extra_headers": ["X-Caller"]}, {"mcp_access_groups": ["everyone"]}],
    ids=["caller-header", "access-group"],
)
def test_more_than_a_plain_server_is_a_proxy_admins_to_approve(
    fields: dict[str, object], scenario: Scenario, two_proxies: tuple[Gateway, Gateway]
) -> None:
    first, second = two_proxies
    server_id: Final = _submitted(first, scenario, **fields)
    reviewer: Final = holder(scenario, READ, APPROVE, SETTINGS, "mcp.server.connection.update")
    seen: Final = _listed(second, reviewer, server_id)["updated_at"]

    approve: Final = _decide(second, reviewer, server_id, "approve", seen)
    waiting: Final = _state(server_id)
    status, decided = _decide(second, reviewer, server_id, "reject", seen)

    assert approve == (403, ADMIN_ONLY)
    assert waiting == "pending_review"
    assert status == 200, decided


def test_deciding_without_read_is_refused(scenario: Scenario, two_proxies: tuple[Gateway, Gateway]) -> None:
    first, second = two_proxies
    server_id: Final = _submitted(first, scenario)
    seen: Final = _listed(first, first.key, server_id)["updated_at"]
    reviewer: Final = holder(scenario, APPROVE)

    answers: Final = [_decide(second, reviewer, server_id, verb, seen) for verb in ("approve", "reject")]

    missing: Final = {"detail": {"error": f"Your roles do not include this. Missing: {READ}"}}
    assert answers == [(403, missing), (403, missing)]
    assert _state(server_id) == "pending_review"


def test_a_caller_without_a_role_is_refused_the_queue_and_a_decision(
    scenario: Scenario, two_proxies: tuple[Gateway, Gateway]
) -> None:
    first, second = two_proxies
    server_id: Final = _submitted(first, scenario)
    seen: Final = _listed(first, first.key, server_id)["updated_at"]
    nobody: Final = holder(scenario)

    queue: Final = second.request("GET", "/v1/mcp/server/submissions", key=nobody)
    decisions: Final = [_decide(second, nobody, server_id, verb, seen)[0] for verb in ("approve", "reject")]

    assert (queue.status_code, decisions) == (403, [403, 403]), queue.text
    assert _state(server_id) == "pending_review"


def test_a_bad_decision_is_refused(scenario: Scenario, two_proxies: tuple[Gateway, Gateway]) -> None:
    first, second = two_proxies
    server_id: Final = _submitted(first, scenario)
    reviewer: Final = holder(scenario, READ, APPROVE)

    unknown: Final = [_decide(second, reviewer, "no-such-server", verb, None)[0] for verb in ("approve", "reject")]
    bodiless: Final = second.request("PUT", f"/v1/mcp/server/{server_id}/reject", key=reviewer)

    assert unknown == [404, 404]
    assert bodiless.status_code == 422, bodiless.text
    assert _state(server_id) == "pending_review"


def _grant(proxy: Gateway, scenario: Scenario, way: str, server_id: str) -> None:
    """Names the server before it is in service, as a grant left over from a deleted server would."""
    if way == "name-on-a-key":
        (row,) = stored_rows(server_id)
        scenario.key(object_permission={"mcp_servers": [str(row["server_name"])]})
        return
    if way == "name-of-another-submissions-access-group":
        (row,) = stored_rows(server_id)
        _submitted(proxy, scenario, mcp_access_groups=[str(row["server_name"])])
        return
    if way == "name-of-a-toolset":
        (row,) = stored_rows(server_id)
        path, body, field = "/v1/mcp/toolset", {"toolset_name": str(row["server_name"]), "tools": []}, "toolset_id"
    elif way == "id-in-an-access-group":
        path, body = "/v1/access_group", {"access_group_name": uuid.uuid4().hex, "access_mcp_server_ids": [server_id]}
        field = "access_group_id"
    else:
        tools: Final = [{"server_id": server_id, "tool_name": "add"}]
        path, body, field = "/v1/mcp/toolset", {"toolset_name": uuid.uuid4().hex, "tools": tools}, "toolset_id"
    response: Final = proxy.request("POST", path, body)
    assert response.status_code == 201, response.text
    scenario.cleanups.callback(proxy.request, "DELETE", f"{path}/{response.json()[field]}")


@pytest.mark.parametrize(
    "way",
    [
        "name-on-a-key",
        "id-in-an-access-group",
        "id-in-a-toolset",
        "name-of-a-toolset",
        "name-of-another-submissions-access-group",
    ],
)
def test_a_server_that_something_already_names_is_a_proxy_admins_to_approve(
    way: str, scenario: Scenario, two_proxies: tuple[Gateway, Gateway]
) -> None:
    first, second = two_proxies
    server_id: Final = _submitted(first, scenario)
    _grant(first, scenario, way, server_id)
    seen: Final = _listed(first, first.key, server_id)["updated_at"]

    approve: Final = _decide(second, holder(scenario, READ, APPROVE), server_id, "approve", seen)

    assert approve == (403, ADMIN_ONLY)
    assert _state(server_id) == "pending_review"


def test_an_approved_server_is_served_by_both_proxies(scenario: Scenario, two_proxies: tuple[Gateway, Gateway]) -> None:
    first, second = two_proxies
    user_id: Final = person(scenario)
    own: Final = scenario.key(user_id=user_id)
    with mcp_peer() as peer:
        server_id: Final = _submitted(first, scenario, user_id, url=peer.url, auth_type="none", credentials=None)
        before: Final = listed_tools(second, own)
        seen: Final = _listed(second, first.key, server_id)["updated_at"]

        status, decided = _decide(second, holder(scenario, READ, APPROVE), server_id, "approve", seen)

        assert status == 200, decided
        assert server_id not in str(before)
        assert listed_tools(second, own, server_id)
        assert listed_tools(first, first.key, server_id)


def test_deleting_a_waiting_submission_takes_what_rejecting_it_does(
    scenario: Scenario, two_proxies: tuple[Gateway, Gateway]
) -> None:
    first, second = two_proxies
    server_id: Final = _submitted(first, scenario)
    path: Final = f"/v1/mcp/server/{server_id}"

    refused: Final = second.request("DELETE", path, key=holder(scenario, "mcp.server.delete"))
    waiting: Final = _state(server_id)
    deleted: Final = second.request("DELETE", path, key=holder(scenario, "mcp.server.delete", READ, APPROVE))

    assert (refused.status_code, waiting) == (403, "pending_review"), refused.text
    assert deleted.status_code == 202, deleted.text
    assert stored_rows(server_id) == []


@contextmanager
def _trigger(server_id: str, when: str, change: str) -> Iterator[None]:
    """Runs ``change`` in the database after a decision on this server is written."""
    name: Final = f"decided_{uuid.uuid4().hex}"
    write_rows(
        f"CREATE FUNCTION {name}() RETURNS trigger LANGUAGE plpgsql AS $body$ BEGIN {change}; RETURN NULL; END $body$",
        (),
    )
    try:
        write_rows(
            f'CREATE CONSTRAINT TRIGGER {name} AFTER UPDATE ON "LiteLLM_MCPServerTable" {when} FOR EACH ROW '
            f"WHEN (new.server_id = '{server_id}' AND old.approval_status = 'pending_review') "
            f"EXECUTE FUNCTION {name}()",
            (),
        )
        yield
    finally:
        write_rows(f"DROP FUNCTION {name}() CASCADE", ())


def test_a_change_that_follows_the_decision_is_not_reported_as_the_reviewers(
    scenario: Scenario, two_proxies: tuple[Gateway, Gateway]
) -> None:
    first, second = two_proxies
    server_id: Final = _submitted(first, scenario, description="as seen")
    reviewer: Final = holder(scenario, READ, APPROVE)
    seen: Final = _listed(second, reviewer, server_id)["updated_at"]
    later: Final = (
        f"""UPDATE "LiteLLM_MCPServerTable" SET description = 'changed later' WHERE server_id = '{server_id}'"""
    )

    with _trigger(server_id, "DEFERRABLE INITIALLY DEFERRED", later):
        status, decided = _decide(second, reviewer, server_id, "approve", seen)

    (row,) = stored_rows(server_id)
    assert (status, decided["description"]) == (200, "as seen"), decided
    assert row["description"] == "changed later"


def test_a_decision_that_cannot_be_read_back_is_not_made(
    scenario: Scenario, two_proxies: tuple[Gateway, Gateway]
) -> None:
    first, second = two_proxies
    server_id: Final = _submitted(first, scenario)
    reviewer: Final = holder(scenario, READ, APPROVE)
    seen: Final = _listed(second, reviewer, server_id)["updated_at"]
    gone: Final = f"""DELETE FROM "LiteLLM_MCPServerTable" WHERE server_id = '{server_id}'"""

    with _trigger(server_id, "NOT DEFERRABLE", gone):
        response: Final = second.client.put(
            f"/v1/mcp/server/{server_id}/approve",
            params={"expected_updated_at": str(seen)},
            headers={"Authorization": f"Bearer {reviewer}"},
        )

    assert response.status_code == 500, response.text
    assert _state(server_id) == "pending_review"
