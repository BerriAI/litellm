from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final
from uuid import uuid4

import pytest
import yaml
from pydantic import JsonValue

from tests.integration._support.client import (
    JSON_OBJECT,
    Gateway,
    Scenario,
    gateway_from_environment,
    list_value,
    object_value,
    string_value,
)
from tests.integration._support.database import write_rows
from tests.integration._support.process import OwnedState, graceful_stop_seconds, owned_proxy

pytestmark: Final = pytest.mark.timeout(2 * graceful_stop_seconds() + 120)
_ROOT: Final = "/v1/change_requests"


@pytest.fixture(scope="module")
def proxy(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("agent_changes")
    config: Final = directory / "config.yaml"
    source: Final = JSON_OBJECT.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    settings: Final = object_value(source["general_settings"])
    settings.update(enable_change_requests=True)
    source["agents"] = [
        {"agent_name": "configuration-only", "agent_card_params": {"url": "https://example.org", "name": "File agent"}}
    ]
    config.write_text(yaml.safe_dump({**source, "general_settings": settings}))
    with (
        gateway_from_environment() as shared,
        owned_proxy(shared, directory, {}, config=config, workers=2, state=OwnedState.PRIVATE) as gateway,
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

    def live(self) -> list[dict[str, JsonValue]]:
        return self.proxy.rows(
            """SELECT version, agent_card_params->>'description' AS description, rpm_limit
               FROM "LiteLLM_AgentsTable" WHERE agent_id=%s""",
            (self.agent,),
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
