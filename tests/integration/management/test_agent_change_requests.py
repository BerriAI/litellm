from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from typing import Final
from uuid import uuid4

import httpx
import psycopg
import pytest
import yaml
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule, run_state_machine_as_test
from pydantic import JsonValue

from tests.integration._support.client import (
    JSON_OBJECT,
    Gateway,
    Scenario,
    eventually,
    gateway_from_environment,
    held,
    list_value,
    object_value,
    string_value,
)
from tests.integration._support.database import write_rows
from tests.integration._support.generation import LIFECYCLE_SETTINGS, bounded_http_requests
from tests.integration._support.process import OwnedState, graceful_stop_seconds, owned_proxy
from tests.integration._support.wire import Reply, Request, Wire, wire_server

pytestmark: Final = pytest.mark.timeout(2 * graceful_stop_seconds() + 120)
_ROOT: Final = "/v1/change_requests"
_WAITING: Final = """
SELECT count(*) AS waiting FROM pg_stat_activity
 WHERE datname=current_database() AND wait_event_type='Lock'
   AND query LIKE %s AND cardinality(pg_blocking_pids(pid)) > 0
"""


@dataclass(frozen=True)
class Receiver:
    release: Event = field(default_factory=Event)
    unavailable: Event = field(default_factory=Event)

    def respond(self, request: Request) -> Reply:
        if self.unavailable.is_set():
            return Reply(status=503)
        return Reply(chunks=(b"{}",), gate_before_first=self.release)


@pytest.fixture(scope="module")
def alerts() -> Iterator[tuple[Wire, Receiver]]:
    receiver: Final = Receiver()
    receiver.release.set()
    with wire_server(receiver.respond) as server:
        yield server, receiver


@pytest.fixture(scope="module")
def proxy(tmp_path_factory: pytest.TempPathFactory, alerts: tuple[Wire, Receiver]) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("agent_changes")
    config: Final = directory / "config.yaml"
    source: Final = JSON_OBJECT.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    settings: Final = object_value(source["general_settings"])
    settings.update(enable_change_requests=True, alerting=["webhook"])
    source["agents"] = [
        {"agent_name": "configuration-only", "agent_card_params": {"url": "https://example.org", "name": "File agent"}}
    ]
    config.write_text(yaml.safe_dump({**source, "general_settings": settings}))
    with (
        gateway_from_environment() as shared,
        owned_proxy(
            shared, directory, {"WEBHOOK_URL": alerts[0].url}, config=config, workers=2, state=OwnedState.PRIVATE
        ) as gateway,
    ):
        yield gateway


@dataclass(frozen=True)
class Review:
    proxy: Gateway
    team: str
    agent: str
    owner: str = field(repr=False)
    peer: str = field(repr=False)
    admin: str = field(repr=False)
    marker: str = field(repr=False)

    def propose(self, author: str, description: str, version: int = 3) -> str:
        response: Final = self.proxy.request(
            "POST",
            _ROOT,
            {
                "team_id": self.team,
                "resource_type": "agent",
                "resource_id": self.agent,
                "made_from": version,
                "change": {"agent_card_params": {"description": description}},
            },
            key=author,
        )
        assert response.status_code == 201, response.status_code
        assert self.marker not in response.text
        body: Final = JSON_OBJECT.validate_json(response.content)
        assert body["actions"] == ["withdraw"]
        return f"{_ROOT}/{string_value(body['id'])}"

    def deploy(self, path: str) -> httpx.Response:
        return self.proxy.request("POST", f"{path}/decide", {"deploy": True}, key=self.admin)

    def live(self) -> list[dict[str, JsonValue]]:
        return self.proxy.rows(
            """SELECT version, agent_card_params->>'description' AS description, rpm_limit
               FROM "LiteLLM_AgentsTable" WHERE agent_id=%s""",
            (self.agent,),
        )

    def wait_for_lock(self, table: str) -> None:
        eventually(
            lambda: self.proxy.rows(_WAITING, (f'%"{table}"%',)),
            lambda rows: rows == [{"waiting": 1}],
            seconds=2,
        )


@contextmanager
def _reviewed_agent(proxy: Gateway) -> Iterator[Review]:
    with proxy.scenario() as scenario:
        team: Final = scenario.team()
        owner: Final = scenario.key(user_id=scenario.member(team), team_id=team)
        peer: Final = scenario.key(user_id=scenario.member(team), team_id=team)
        admin: Final = scenario.key(user_id=scenario.user(user_role="proxy_admin"))
        marker: Final = "test-protected-" + uuid4().hex[:10]
        name: Final = "review-" + uuid4().hex
        card: Final[dict[str, JsonValue]] = {
            "name": name,
            "description": "first",
            "url": proxy.upstream_url + "/",
            "version": "1.0",
            "protocolVersion": "0.3",
            "capabilities": {},
            "skills": [],
            "defaultInputModes": ["text"],
            "defaultOutputModes": ["text"],
        }
        created: Final = proxy.post(
            "/v1/agents",
            {
                "agent_name": name,
                "agent_card_params": card,
                "litellm_params": {"api_key": marker},
                "static_headers": {"X-Test": marker},
                "rpm_limit": 500,
                "object_permission": {"agents": ["granted"], "mcp_tool_permissions": {"server": ["search"]}},
            },
        )
        agent: Final = string_value(created["agent_id"])
        for description in ("second", "third"):
            saved = proxy.request(
                "PATCH", f"/v1/agents/{agent}", {"agent_card_params": {**card, "description": description}}
            )
            assert saved.status_code == 200
        case: Final = Review(proxy, team, agent, owner, peer, admin, marker)
        assert case.live() == [{"version": 3, "description": "third", "rpm_limit": 500}]
        yield case
        deleted: Final = proxy.request("DELETE", f"/v1/agents/{agent}")
        assert deleted.json() == {"message": f"Agent {agent} deleted successfully"}


@pytest.fixture
def review(proxy: Gateway) -> Iterator[Review]:
    with _reviewed_agent(proxy) as case:
        yield case


def test_delegated_proposals_require_membership_in_the_selected_team(proxy: Gateway) -> None:
    with proxy.scenario() as scenario:
        team: Final = scenario.team()
        member: Final = scenario.member(team)
        outsider: Final = scenario.user(user_role="internal_user")
        change: Final[dict[str, JsonValue]] = {
            "resource_type": "agent",
            "team_id": team,
            "change": {"agent_name": f"delegated-{uuid4()}"},
        }
        unbound: Final = proxy.request("POST", _ROOT, change, key=scenario.key(user_id=member))
        assert unbound.status_code == 403
        denied: Final = proxy.request("POST", _ROOT, change, headers={"X-LiteLLM-Impersonate-User": outsider})
        assert denied.status_code == 403
        assert denied.json()["detail"]["code"] == "membership_required"

        response: Final = proxy.request("POST", _ROOT, change, headers={"X-LiteLLM-Impersonate-User": member})
        assert response.status_code == 201, response.status_code
        proposal: Final = JSON_OBJECT.validate_json(response.content)
        assert (proposal["created_by"], proposal["team_id"], proposal["status"]) == (member, team, "proposed")
        agent: Final = string_value(proposal["resource_id"])
        assert proxy.rows('SELECT agent_id FROM "LiteLLM_AgentsTable" WHERE agent_id=%s', (agent,)) == []


def test_a_create_may_send_null_for_the_agent_it_does_not_have_yet(review: Review) -> None:
    body: Final[dict[str, JsonValue]] = {
        "resource_type": "agent",
        "team_id": review.team,
        "resource_id": None,
        "made_from": None,
        "change": {"agent_name": f"new-{uuid4()}"},
    }
    created: Final = review.proxy.request("POST", _ROOT, body, key=review.owner)
    assert created.status_code == 201, created.status_code
    assert JSON_OBJECT.validate_json(created.content)["kind"] == "proposal_create"
    blank: Final = review.proxy.request("POST", _ROOT, {**body, "resource_id": " "}, key=review.owner)
    assert (blank.status_code, blank.json()["detail"]["message"]) == (400, "Select an agent.")


def test_deployment_cannot_replace_a_configured_agent(review: Review) -> None:
    name: Final = "configuration-only"
    listing: Final = review.proxy.request("GET", "/v1/agents", key=review.admin)
    assert listing.status_code == 200
    assert name in [object_value(agent)["agent_name"] for agent in list_value(listing.json())]
    response: Final = review.proxy.request(
        "POST",
        _ROOT,
        {"resource_type": "agent", "team_id": review.team, "change": {"agent_name": name}},
        key=review.owner,
    )
    assert response.status_code == 201
    path: Final = _ROOT + "/" + string_value(JSON_OBJECT.validate_json(response.content)["id"])
    result: Final = review.deploy(path)
    assert result.status_code == 409
    assert result.json()["detail"]["code"] == "name_conflict"
    assert review.proxy.request("GET", path, key=review.admin).json()["status"] == "proposed"
    assert review.proxy.rows('SELECT agent_id FROM "LiteLLM_AgentsTable" WHERE agent_name=%s', (name,)) == []


def test_management_reads_return_the_config_and_version_together(review: Review) -> None:
    path: Final = f"/v1/agents/{review.agent}"

    def read(version: int, description: str) -> dict[str, JsonValue]:
        detail: Final = review.proxy.request("GET", path, key=review.admin)
        assert detail.status_code == 200, detail.status_code
        row: Final = JSON_OBJECT.validate_json(detail.content)
        card: Final = object_value(row["agent_card_params"])
        assert (row["version"], card["description"]) == (version, description)
        assert row["static_headers"] == {"X-Test": review.marker}
        assert row["litellm_params"] == {"api_key": "REDACTED_BY_LITELM", "is_public": False}
        permission: Final = object_value(row["object_permission"])
        assert permission["agents"] == ["granted"]
        assert permission["mcp_tool_permissions"] == {"server": ["search"]}
        # The response has always carried these empty Prisma relations, and never the ignored column.
        assert {"teams", "verification_tokens"} < permission.keys()
        assert "mcp_auth_profiles" not in permission
        listing: Final = review.proxy.request("GET", "/v1/agents", key=review.admin)
        assert listing.status_code == 200, listing.status_code
        agents: Final = tuple(map(object_value, list_value(listing.json())))
        (listed,) = (agent for agent in agents if agent["agent_id"] == review.agent)
        assert listed["version"] == version
        assert listed["agent_card_params"] == card
        assert listed["static_headers"] == row["static_headers"]
        assert listed["litellm_params"] == row["litellm_params"]
        assert listed["object_permission"] == permission
        return card

    initial: Final = read(3, "third")
    response: Final = review.proxy.request("PATCH", path, {"agent_card_params": {**initial, "description": "updated"}})
    assert response.status_code == 200, response.status_code
    assert JSON_OBJECT.validate_json(response.content)["version"] == 4
    read(4, "updated")


def test_a_managed_agents_last_sign_in_keeps_its_time_zone(review: Review) -> None:
    write_rows(
        """INSERT INTO "LiteLLM_AgentIdentity" (agent_id, provider, issuer, tenant_id, client_id, revision,
                                                last_authenticated_at)
           VALUES (%s, 'microsoft_entra', 'https://issuer.example.com', %s, 'client', 'r', '2026-01-02 03:04:05.678')""",
        (review.agent, review.team),
        database_url=review.proxy.database_url,
    )
    detail: Final = review.proxy.request("GET", f"/v1/agents/{review.agent}", key=review.admin)
    identity: Final = object_value(JSON_OBJECT.validate_json(detail.content)["identity"])
    assert (identity["client_id"], identity["last_authenticated_at"]) == ("client", "2026-01-02T03:04:05.678000Z")


def test_a_nul_character_is_the_callers_mistake_and_not_an_outage(review: Review) -> None:
    for method, path, body in (
        ("GET", f"{_ROOT}/a%00b", None),
        ("POST", f"{_ROOT}/a%00b/withdraw", None),
        ("POST", "/v1/agents/a%00b/rollback", {"version": 1, "expected_version": 2}),
    ):
        assert review.proxy.request(method, path, body, key=review.admin).status_code == 404
    edit: Final[dict[str, JsonValue]] = {
        "resource_type": "agent",
        "team_id": review.team,
        "resource_id": review.agent,
        "made_from": 3,
        "change": {"agent_card_params": {"description": "d"}},
    }
    pending: Final = review.propose(review.owner, "pending")
    for path, sent, field_name in (
        (_ROOT, {**edit, "team_id": "a\x00b"}, "team_id"),
        (_ROOT, {**edit, "resource_id": "a\x00b"}, "resource_id"),
        (f"{pending}/decide", {"deploy": False, "note": "a\x00b"}, "note"),
    ):
        refused = review.proxy.request("POST", path, sent, key=review.admin if "note" in sent else review.owner)
        assert (refused.status_code, refused.json()["detail"]["field"]) == (400, field_name)
    listing: Final = review.proxy.request("GET", _ROOT, params={"resource_id": "a\x00b"}, key=review.owner)
    assert (listing.status_code, listing.json()["detail"]["field"]) == (400, "resource_id")


def test_queue_pages_merge_tied_creates_and_edits_without_crossing_owners(review: Review) -> None:
    proxy: Final = review.proxy
    edit_ids: Final = tuple(review.propose(review.owner, text).rsplit("/", 1)[1] for text in ("first", "second"))
    other_id: Final = review.propose(review.peer, "another author").rsplit("/", 1)[1]
    response: Final = proxy.request(
        "POST",
        _ROOT,
        {"team_id": review.team, "resource_type": "agent", "change": {"agent_name": "new-" + review.agent}},
        key=review.owner,
    )
    assert response.status_code == 201
    create_id: Final = string_value(JSON_OBJECT.validate_json(response.content)["id"])
    assert proxy.database_url
    with psycopg.connect(proxy.database_url) as db:
        tied: Final = db.execute(
            'UPDATE "LiteLLM_AgentRevision" SET created_at=CURRENT_TIMESTAMP WHERE team_id=%s', (review.team,)
        )
        assert tied.rowcount == 4

    def page(**params: str) -> dict[str, JsonValue]:
        result: Final = proxy.request("GET", _ROOT, key=review.owner, params={"status": "proposed", **params})
        assert result.status_code == 200
        return JSON_OBJECT.validate_json(result.content)

    first: Final = page(limit="1")
    cursor: Final = string_value(first["next_cursor"])
    second: Final = page(limit="2", cursor=cursor)
    assert second["next_cursor"] is None
    rows: Final = list_value(first["items"]) + list_value(second["items"])
    assert [object_value(row)["id"] for row in rows] == sorted((*edit_ids, create_id), reverse=True)
    assert all("config" not in object_value(row) for row in rows)
    filtered: Final = page(resource_id=review.agent)
    assert [object_value(row)["id"] for row in list_value(filtered["items"])] == sorted(edit_ids, reverse=True)
    peer: Final = proxy.request("GET", _ROOT, key=review.peer, params={"status": "proposed", "cursor": cursor})
    assert peer.status_code == 400 and peer.json()["detail"]["code"] == "invalid_page"
    own: Final = proxy.request("GET", _ROOT, key=review.peer, params={"status": "proposed"})
    assert [row["id"] for row in own.json()["items"]] == [other_id]


def test_only_one_review_deploys_and_rollback_creates_a_fresh_version(review: Review) -> None:
    proxy: Final = review.proxy
    first: Final = review.propose(review.owner, "first change")
    second: Final = review.propose(review.peer, "second change")
    detail: Final = proxy.request("GET", first, key=review.admin)
    assert review.marker not in detail.text
    assert detail.json()["diff"]["changed_public_fields"] == {
        "agent_card_params.description": {
            "old_json": '"third"',
            "proposed_json": '"first change"',
        }
    }
    assert proxy.database_url
    with ThreadPoolExecutor(max_workers=2) as pool:
        with psycopg.connect(proxy.database_url) as lock:
            lock.execute('SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id=%s FOR UPDATE', (review.agent,))
            winner: Final = pool.submit(review.deploy, first)
            review.wait_for_lock("LiteLLM_AgentsTable")
            loser: Final = pool.submit(review.deploy, second)
            review.wait_for_lock("LiteLLM_TeamTable")
            assert review.live() == [{"version": 3, "description": "third", "rpm_limit": 500}]
        assert winner.result(timeout=10).status_code == 200
        stale: Final = loser.result(timeout=10)
    assert stale.status_code == 409
    assert stale.json()["detail"]["code"] == "stale_version"
    assert stale.json()["detail"]["current_version"] == 4
    assert review.live() == [{"version": 4, "description": "first change", "rpm_limit": 500}]
    pending: Final = JSON_OBJECT.validate_json(proxy.request("GET", second, key=review.admin).content)
    assert pending["status"] == "proposed" and pending["actions"] == ["reject"]
    assert pending["suggested_change"] is None
    draft: Final = proxy.request("GET", second, key=review.peer)
    assert review.marker not in draft.text
    assert draft.json()["current_version"] == 4
    assert draft.json()["suggested_change"] == {"agent_card_params": {"description": "second change"}}
    assert review.deploy(first).json()["detail"]["code"] == "already_decided"
    rollback: Final = f"/v1/agents/{review.agent}/rollback"
    body: Final[dict[str, JsonValue]] = {"version": 3, "expected_version": 4}
    restored: Final = proxy.post(rollback, body, key=review.admin)
    assert restored["restored_from"] == 3 and restored["version"] == 5
    assert proxy.request("POST", rollback, body, key=review.admin).status_code == 409
    assert review.deploy(second).status_code == 409
    assert review.live() == [{"version": 5, "description": "third", "rpm_limit": 500}]
    history: Final = proxy.request(
        "GET", _ROOT, params={"status": "deployed", "resource_id": review.agent}, key=review.admin
    )
    items: Final = list_value(JSON_OBJECT.validate_json(history.content)["items"])
    assert [object_value(row)["version"] for row in items] == [5, 4, 3, 2, 1]
    reconciled: Final = review.propose(review.peer, "second change", version=5)
    assert review.deploy(reconciled).status_code == 200
    assert review.live() == [{"version": 6, "description": "second change", "rpm_limit": 500}]


def test_a_withdrawal_during_deployment_preparation_wins_without_a_live_write(review: Review) -> None:
    proxy: Final = review.proxy
    proposal: Final = review.propose(review.owner, "not deployed")
    assert proxy.database_url
    with ThreadPoolExecutor(max_workers=1) as pool:
        with psycopg.connect(proxy.database_url) as lock:
            lock.execute('SELECT 1 FROM "LiteLLM_TeamTable" WHERE team_id=%s FOR UPDATE', (review.team,))
            decision: Final = pool.submit(review.deploy, proposal)
            review.wait_for_lock("LiteLLM_TeamTable")
            result: Final = proxy.request("POST", f"{proposal}/withdraw", key=review.owner)
            assert result.status_code == 200 and result.json()["status"] == "withdrawn"
        response: Final = decision.result(timeout=10)
    assert response.status_code == 409 and response.json()["detail"]["code"] == "already_decided"
    assert review.live() == [{"version": 3, "description": "third", "rpm_limit": 500}]


def _viewer(scenario: Scenario) -> str:
    return scenario.key(user_id=scenario.user(user_role="proxy_admin_viewer"))


def test_only_the_author_and_admins_can_read_a_proposal(review: Review) -> None:
    proxy: Final = review.proxy
    path: Final = review.propose(review.owner, "rewrite")
    for reader, actions in ((review.owner, ["withdraw"]), (review.admin, ["deploy", "reject"])):
        shown = proxy.request("GET", path, key=reader)
        assert shown.status_code == 200, shown.text
        assert (shown.json()["status"], shown.json()["actions"]) == ("proposed", actions)
        assert review.marker not in shown.text
    with proxy.scenario() as scenario:
        for stranger in (review.peer, _viewer(scenario)):
            for unseen in (path, f"{_ROOT}/absent"):
                hidden = proxy.request("GET", unseen, key=stranger)
                assert (hidden.status_code, hidden.json()) == (404, {"detail": "Not Found"})


def test_only_the_author_can_withdraw_a_proposal_and_only_once(review: Review) -> None:
    proxy: Final = review.proxy
    path: Final = review.propose(review.owner, "rewrite")

    def withdraw(key: str) -> tuple[int, JsonValue]:
        response: Final = proxy.request("POST", f"{path}/withdraw", {}, key=key)
        body: Final = JSON_OBJECT.validate_json(response.content)
        if response.status_code == 200:
            return 200, body["status"]
        detail: Final = body["detail"]
        return response.status_code, detail["code"] if isinstance(detail, dict) else detail

    with proxy.scenario() as scenario:
        for stranger in (review.peer, _viewer(scenario)):
            assert withdraw(stranger) == (404, "Not Found")
    assert withdraw(review.admin) == (403, "wrong_actor")
    assert withdraw(review.owner) == (200, "withdrawn")
    assert withdraw(review.owner) == (409, "already_decided")
    assert review.live() == [{"version": 3, "description": "third", "rpm_limit": 500}]


def test_only_an_admin_decides_and_a_rejection_tells_the_author_why(review: Review) -> None:
    proxy: Final = review.proxy
    path: Final = review.propose(review.owner, "rewrite")
    with proxy.scenario() as scenario:
        for stranger in (review.peer, _viewer(scenario)):
            denied = proxy.request("POST", f"{path}/decide", {"deploy": True}, key=stranger)
            assert (denied.status_code, denied.json()) == (404, {"detail": "Not Found"})
    own: Final = proxy.request("POST", f"{path}/decide", {"deploy": True}, key=review.owner)
    assert (own.status_code, own.json()["detail"]["code"]) == (403, "wrong_actor")
    rejected: Final = proxy.post(f"{path}/decide", {"deploy": False, "note": "Revise the title"}, key=review.admin)
    assert rejected["status"] == "rejected"
    seen: Final = JSON_OBJECT.validate_json(proxy.request("GET", path, key=review.owner).content)
    assert seen["note"] == "Revise the title"
    assert seen["suggested_change"] == {"agent_card_params": {"description": "rewrite"}}
    assert proxy.request("POST", f"{path}/withdraw", {}, key=review.owner).status_code == 409
    assert review.live() == [{"version": 3, "description": "third", "rpm_limit": 500}]


@pytest.mark.parametrize("damage", ("proposal", "live agent"))
@pytest.mark.parametrize("action", ("reject", "withdraw"))
def test_a_proposal_that_can_no_longer_be_read_can_still_be_closed(review: Review, action: str, damage: str) -> None:
    path: Final = review.propose(review.owner, "rewrite")
    table, column, key, damaged = (
        ("LiteLLM_AgentRevision", "config", "id", "v1:acr-gcm:unreadable")
        if damage == "proposal"
        else ("LiteLLM_AgentsTable", "litellm_params", "agent_id", "[1]")
    )
    write_rows(
        f'UPDATE "{table}" SET {column}=%s WHERE {key}=%s',
        (damaged, path.rpartition("/")[2] if damage == "proposal" else review.agent),
        database_url=review.proxy.database_url,
    )
    shown: Final = JSON_OBJECT.validate_json(review.proxy.request("GET", path, key=review.admin).content)
    assert (shown["status"], shown["diff"], shown["actions"]) == ("proposed", None, ["reject"])
    assert review.deploy(path).json()["detail"]["code"] == "unreadable_version"
    closed: Final = (
        review.proxy.request("POST", f"{path}/decide", {"deploy": False, "note": "Unreadable"}, key=review.admin)
        if action == "reject"
        else review.proxy.request("POST", f"{path}/withdraw", {}, key=review.owner)
    )
    assert closed.status_code == 200, closed.text
    assert closed.json()["status"] == {"reject": "rejected", "withdraw": "withdrawn"}[action]
    assert review.marker not in closed.text


@pytest.mark.parametrize("explicit", [True, False])
def test_a_team_can_use_the_agent_it_created_as_soon_as_it_deploys(review: Review, explicit: bool) -> None:
    proxy: Final = review.proxy
    original: Final = (review.agent,) if explicit else ()
    if explicit:
        granted: Final = proxy.request(
            "POST", "/team/update", {"team_id": review.team, "object_permission": {"agents": [review.agent]}}
        )
        assert granted.status_code == 200, granted.text

    def visible(_: int) -> tuple[str, frozenset[str]]:
        """What one worker lists. Both requests share a connection, so the same worker answers them."""
        with httpx.Client(base_url=proxy.client.base_url, timeout=proxy.client.timeout) as connection:
            worker: Final = connection.get("/health/integration-database").headers["x-integration-worker-pid"]
            listing: Final = connection.get("/v1/agents", headers={"Authorization": f"Bearer {review.owner}"})
        assert listing.status_code == 200, listing.text
        return worker, frozenset(string_value(object_value(item)["agent_id"]) for item in list_value(listing.json()))

    def lists() -> frozenset[tuple[str, frozenset[str]]]:
        with ThreadPoolExecutor(max_workers=8) as pool:
            return frozenset(pool.map(visible, range(16)))

    def every_worker_lists(*agents: str) -> Callable[[frozenset[tuple[str, frozenset[str]]]], bool]:
        return lambda seen: len(seen) == proxy.workers and {found for _, found in seen} == {frozenset(agents)}

    # Every worker has to hold the team's old permission in memory before the deployment.
    eventually(lists, every_worker_lists(*original), seconds=20)
    proposed: Final = proxy.request(
        "POST",
        _ROOT,
        {"resource_type": "agent", "team_id": review.team, "change": {"agent_name": f"granted-{uuid4().hex}"}},
        key=review.owner,
    )
    assert proposed.status_code == 201, proposed.text
    body: Final = JSON_OBJECT.validate_json(proposed.content)
    created: Final = string_value(body["resource_id"])
    assert review.deploy(f"{_ROOT}/{string_value(body['id'])}").status_code == 200
    try:
        eventually(lists, every_worker_lists(*original, created), seconds=20)
        scoped: Final = proxy.request("GET", "/v1/agents", params={"proposal_team_id": review.team}, key=review.owner)
        assert scoped.status_code == 200, scoped.text
        assert {object_value(row)["agent_id"] for row in list_value(scoped.json())} == {*original, created}
        forbidden: Final = proxy.request("GET", "/v1/agents", params={"proposal_team_id": "other"}, key=review.owner)
        assert forbidden.status_code == 403
        assert review.propose(review.owner, "existing access stays intact")
    finally:
        assert proxy.request("DELETE", f"/v1/agents/{created}").status_code == 200


@pytest.mark.parametrize(
    ("content_type", "raw", "status"),
    (
        ("application/json", b"", 200),
        ("application/json", b"{}", 200),
        ("application/x-www-form-urlencoded", b"", 200),
        ("application/x-www-form-urlencoded", b"note=done", 400),
        ("application/x-www-form-urlencoded", b"&", 400),
        ("application/json", b"null", 400),
        ("application/json", b"[]", 400),
        ("application/json", b'{"note":"done"}', 400),
        ("application/json", b"{", 400),
    ),
)
def test_withdrawal_only_accepts_no_bytes_or_an_empty_json_object(
    review: Review, content_type: str, raw: bytes, status: int
) -> None:
    path: Final = review.propose(review.owner, "new description")
    response: Final = review.proxy.client.post(
        f"{path}/withdraw",
        content=raw,
        headers={"Authorization": f"Bearer {review.owner}", "Content-Type": content_type},
    )
    assert response.status_code == status
    if status == 400:
        detail: Final = object_value(JSON_OBJECT.validate_json(response.content)["detail"])
        assert detail["code"] == "invalid_body" and detail["field"] == "body" and detail["message"]
    stored: Final = review.proxy.request("GET", path, key=review.owner)
    assert JSON_OBJECT.validate_json(stored.content)["status"] == ("withdrawn" if status == 200 else "proposed")


def test_bad_page_and_decision_note_identify_the_field_without_changing_the_proposal(review: Review) -> None:
    for parameter, value in (("limit", "0"), ("limit", "101"), ("cursor", "malformed")):
        response = review.proxy.request("GET", _ROOT, params={parameter: value}, key=review.owner)
        assert response.status_code == 400
        detail = object_value(JSON_OBJECT.validate_json(response.content)["detail"])
        assert (detail["code"], detail["field"]) == ("invalid_page", parameter)
    path: Final = review.propose(review.owner, "pending")
    decision: Final = review.proxy.request(
        "POST", path + "/decide", {"deploy": True, "note": "𐍈" * 2001}, key=review.admin
    )
    assert decision.status_code == 400
    assert decision.json()["detail"]["code"] == "invalid_note"
    assert review.proxy.request("GET", path, key=review.owner).json()["status"] == "proposed"
    assert review.live() == [{"version": 3, "description": "third", "rpm_limit": 500}]


def test_only_committed_changes_notify_even_with_a_slow_or_unavailable_receiver(
    review: Review, alerts: tuple[Wire, Receiver]
) -> None:
    server, receiver = alerts
    events: Final[list[dict[str, JsonValue]]] = []

    def read() -> list[dict[str, JsonValue]]:
        for request in server.drain():
            body = JSON_OBJECT.validate_json(request.body)
            if body.get("proposal_id") in ids:
                events.append(body)
        return events

    receiver.release.clear()
    try:
        first: Final = review.propose(review.owner, "first proposal")
        ids: Final = [first.rsplit("/", 1)[1]]
        eventually(read, lambda sent: len(sent) == 1)
        assert review.live() == [{"version": 3, "description": "third", "rpm_limit": 500}]
    finally:
        receiver.release.set()
    second: Final = review.propose(review.peer, "second proposal")
    ids.append(second.rsplit("/", 1)[1])
    eventually(read, lambda sent: len(sent) == 2)
    assert review.deploy(first).status_code == 200
    eventually(read, lambda sent: len(sent) == 3)
    assert review.deploy(second).status_code == 409
    assert review.deploy(first).status_code == 409
    receiver.unavailable.set()
    try:
        rejected: Final = review.proxy.request(
            "POST", second + "/decide", {"deploy": False, "note": review.marker}, key=review.admin
        )
        assert rejected.status_code == 200
        held(read, lambda sent: len(sent) == 4, holding=0.5)
    finally:
        receiver.unavailable.clear()
    assert events == [
        {"event": "agent_change_proposed", "proposal_id": ids[0], "status": "proposed", "version": None},
        {"event": "agent_change_proposed", "proposal_id": ids[1], "status": "proposed", "version": None},
        {"event": "agent_change_decided", "proposal_id": ids[0], "status": "deployed", "version": 4},
        {"event": "agent_change_decided", "proposal_id": ids[1], "status": "rejected", "version": None},
    ]


def test_any_order_of_edits_decisions_and_restores_keeps_one_unbroken_history(proxy: Gateway) -> None:
    class Changes(RuleBasedStateMachine):
        """Predicts every answer from the version each proposal was made from."""

        def __init__(self) -> None:
            super().__init__()
            self.resources = ExitStack()
            self.review = self.resources.enter_context(_reviewed_agent(proxy))
            self.descriptions = {1: "first", 2: "second", 3: "third"}
            self.pending: dict[str, tuple[int, str]] = {}
            self.decided: dict[str, str] = {}
            self.steps = 0

        @property
        def version(self) -> int:
            return len(self.descriptions)

        def _next(self) -> str:
            self.steps += 1
            return f"step {self.steps}"

        def _send(self, method: str, path: str, body: JsonValue, key: str | None = None) -> tuple[int, str | None]:
            response: Final = proxy.request(method, path, body, key=key or self.review.admin)
            detail: Final = JSON_OBJECT.validate_json(response.content).get("detail")
            return response.status_code, None if detail is None else string_value(object_value(detail)["code"])

        @rule()
        def edit(self) -> None:
            agent: Final = f"/v1/agents/{self.review.agent}"
            description: Final = self._next()
            card: Final = object_value(proxy.get(agent)["agent_card_params"])
            changed: Final[JsonValue] = {"agent_card_params": {**card, "description": description}}
            assert self._send("PATCH", agent, changed) == (200, None)
            self.descriptions[self.version + 1] = description

        @rule()
        def propose(self) -> None:
            description: Final = self._next()
            path: Final = self.review.propose(self.review.owner, description, self.version)
            self.pending[path] = (self.version, description)

        @precondition(lambda self: self.pending)
        @rule(data=st.data())
        def deploy(self, data: st.DataObject) -> None:
            path: Final = data.draw(st.sampled_from(tuple(self.pending)))
            made_from, description = self.pending[path]
            fresh: Final = made_from == self.version
            expected: Final = (200, None) if fresh else (409, "stale_version")
            assert self._send("POST", f"{path}/decide", {"deploy": True}) == expected
            if fresh:
                self.descriptions[self.version + 1] = description
                self.decided[path] = "deployed"
                del self.pending[path]

        @precondition(lambda self: self.pending)
        @rule(data=st.data(), withdrawn=st.booleans())
        def close(self, data: st.DataObject, withdrawn: bool) -> None:
            path: Final = data.draw(st.sampled_from(tuple(self.pending)))
            answer: Final = (
                self._send("POST", f"{path}/withdraw", {}, self.review.owner)
                if withdrawn
                else self._send("POST", f"{path}/decide", {"deploy": False, "note": "no"})
            )
            assert answer == (200, None)
            self.decided[path] = "withdrawn" if withdrawn else "rejected"
            del self.pending[path]

        @precondition(lambda self: self.decided)
        @rule(data=st.data(), deploy=st.booleans())
        def decide_again(self, data: st.DataObject, deploy: bool) -> None:
            path: Final = data.draw(st.sampled_from(tuple(self.decided)))
            body: Final[JsonValue] = {"deploy": deploy, "note": "again"}
            assert self._send("POST", f"{path}/decide", body) == (409, "already_decided")

        @rule(data=st.data(), behind=st.booleans())
        def restore(self, data: st.DataObject, behind: bool) -> None:
            source: Final = data.draw(st.integers(1, self.version - 1))
            body: Final[JsonValue] = {"version": source, "expected_version": self.version - behind}
            answer: Final = self._send("POST", f"/v1/agents/{self.review.agent}/rollback", body)
            assert answer == ((409, "stale_version") if behind else (200, None))
            if not behind:
                self.descriptions[self.version + 1] = self.descriptions[source]

        @invariant()
        def the_live_agent_and_its_history_match(self) -> None:
            live: Final = {"version": self.version, "description": self.descriptions[self.version], "rpm_limit": 500}
            assert self.review.live() == [live]
            rows: Final = proxy.rows(
                'SELECT id, version, status FROM "LiteLLM_AgentRevision" WHERE resource_id=%s ORDER BY version',
                (self.review.agent,),
            )
            assert [row["version"] for row in rows if row["version"] is not None] == list(self.descriptions)
            proposals: Final = {f"{_ROOT}/{row['id']}": row["status"] for row in rows}
            expected: Final = {**self.decided, **dict.fromkeys(self.pending, "proposed")}
            assert {path: proposals[path] for path in expected} == expected

        def teardown(self) -> None:
            with budget.cleanup():
                self.resources.close()

    with bounded_http_requests((proxy,), limit=3000) as budget:
        run_state_machine_as_test(Changes, settings=LIFECYCLE_SETTINGS)
