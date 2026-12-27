"""The alerts that change requests send, as a webhook receiver gets them from a real proxy."""

from __future__ import annotations

import uuid
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Final, TypeAlias

import httpx2 as httpx
import pytest
from pydantic import JsonValue

from tests.integration._support.agent_changes import ROOT, Fleet, Person, Site, World, card, fleet, world
from tests.integration._support.client import eventually, gateway_from_environment, string_value
from tests.integration._support.process import graceful_stop_seconds

pytestmark: Final = pytest.mark.timeout(8 * graceful_stop_seconds() + 120)

_Alert: TypeAlias = Mapping[str, JsonValue]


@pytest.fixture(scope="module")
def booted(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Fleet]:
    with gateway_from_environment() as shared, fleet(shared, tmp_path_factory.mktemp("change_alerts")) as running:
        yield running


@pytest.fixture
def seeded(booted: Fleet) -> Iterator[World]:
    with world(booted) as built:
        booted.alerts.drain()
        yield built


def _received(world: World) -> _Alert:
    request: Final = world.fleet.alerts.received.get(timeout=30)
    return world.row("SELECT %s::jsonb AS alert", request.body.decode())["alert"]


def _alert(world: World, event: str, change: str, who: str, status: str, version: int | None = None) -> _Alert:
    return {
        "event": f"agent_change_{event}",
        "proposal_id": change,
        "agent_name": world.name,
        "actor": world.people[who].user_id,
        "status": status,
        "version": version,
    }


def _propose(world: World, site: Site = "alerting", *, made_from: int = 3) -> str:
    change: Final = {"agent_card_params": {"description": "new"}}
    return string_value(world.propose("owner", change, made_from=made_from, site=site)["id"])


def _decide(world: World, actor: str, change: str, *, deploy: bool, site: Site = "alerting") -> httpx.Response:
    body: Final[Mapping[str, JsonValue]] = {"deploy": True} if deploy else {"deploy": False, "note": "no"}
    return world.send(actor, "POST", f"{ROOT}/{change}/decide", body, site)


def _second_admin(world: World) -> Person:
    gateway: Final = world.fleet.at("on")
    user: Final = string_value(
        gateway.post(
            "/user/new",
            {"user_id": f"person-{uuid.uuid4().hex}", "user_role": "proxy_admin", "auto_create_key": False},
        )["user_id"]
    )
    return Person(user, string_value(gateway.post("/key/generate", {"user_id": user})["key"]))


def _waiting_on_a_lock(world: World) -> int:
    waiting: Final = world.row(
        "SELECT count(*) AS n FROM pg_stat_activity WHERE datname = current_database() AND wait_event_type = 'Lock'"
    )["n"]
    assert isinstance(waiting, int)
    return waiting


def test_a_proposal_and_its_approval_are_reported(seeded: World) -> None:
    change: Final = _propose(seeded)
    assert _received(seeded) == _alert(seeded, "proposed", change, "owner", "proposed")

    approved: Final = _decide(seeded, "reviewer", change, deploy=True)

    assert approved.status_code == 200, approved.text
    assert _received(seeded) == _alert(seeded, "decided", change, "reviewer", "deployed", 4)
    assert seeded.fleet.alerts.disconnected.empty()


def test_a_rejection_is_reported(seeded: World) -> None:
    change: Final = _propose(seeded)
    _received(seeded)

    assert _decide(seeded, "reviewer", change, deploy=False).status_code == 200

    assert _received(seeded) == _alert(seeded, "decided", change, "reviewer", "rejected")


def test_a_withdrawal_is_reported(seeded: World) -> None:
    change: Final = _propose(seeded)
    _received(seeded)

    assert seeded.send("owner", "POST", f"{ROOT}/{change}/withdraw", site="alerting").status_code == 200

    assert _received(seeded) == _alert(seeded, "decided", change, "owner", "withdrawn")


def test_a_new_agent_is_named_by_its_proposal(seeded: World) -> None:
    name: Final = "new-" + uuid.uuid4().hex
    change: Final = string_value(
        seeded.propose(
            "owner",
            {"agent_name": name, "agent_card_params": card(name, "first", seeded.fleet.peer.url + "/")},
            made_from=None,
            site="alerting",
        )["id"]
    )

    assert _received(seeded) == {**_alert(seeded, "proposed", change, "owner", "proposed"), "agent_name": name}


def test_refusals_and_restores_are_not_reported(seeded: World) -> None:
    change: Final = _propose(seeded)
    _received(seeded)
    assert _decide(seeded, "reviewer", change, deploy=False).status_code == 200
    _received(seeded)

    assert _decide(seeded, "reviewer", change, deploy=True).status_code == 409
    assert seeded.send("owner", "POST", f"{ROOT}/{change}/withdraw", site="alerting").status_code == 409
    stale: Final = seeded.send(
        "owner",
        "POST",
        ROOT,
        {
            "resource_type": "agent",
            "team_id": seeded.team,
            "resource_id": seeded.agent,
            "made_from": 1,
            "change": {"agent_card_params": {"description": "old"}},
        },
        "alerting",
    )
    assert stale.status_code == 409, stale.text
    restored: Final = seeded.send(
        "reviewer",
        "POST",
        f"/v1/agents/{seeded.agent}/rollback",
        {"version": 2, "expected_version": 3},
        "alerting",
    )
    assert restored.status_code == 200, restored.text
    last: Final = _propose(seeded, made_from=4)

    assert _received(seeded) == _alert(seeded, "proposed", last, "owner", "proposed")


def test_two_admins_deciding_at_once_are_reported_once(seeded: World) -> None:
    admins: Final = replace(seeded, people={**seeded.people, "second": _second_admin(seeded)})
    change: Final = _propose(seeded)
    _received(seeded)
    with ThreadPoolExecutor(2) as pool:
        with seeded.locked('SELECT id FROM "LiteLLM_AgentRevision" WHERE id = %s FOR UPDATE', change):
            deciding: Final = tuple(
                pool.submit(_decide, admins, admin, change, deploy=True) for admin in ("reviewer", "second")
            )
            eventually(lambda: _waiting_on_a_lock(seeded), lambda waiting: waiting == 2)
        answers: Final = tuple(future.result().status_code for future in deciding)
    assert sorted(answers) == [200, 409]
    winner: Final = ("reviewer", "second")[answers.index(200)]
    assert _received(seeded) == _alert(admins, "decided", change, winner, "deployed", 4)

    after: Final = _propose(seeded, made_from=4)

    assert _received(seeded) == _alert(seeded, "proposed", after, "owner", "proposed")


def test_an_approval_whose_caller_hung_up_is_still_reported(seeded: World) -> None:
    change: Final = _propose(seeded)
    _received(seeded)
    reviewer: Final = seeded.people["reviewer"]
    with seeded.locked('SELECT id FROM "LiteLLM_AgentRevision" WHERE id = %s FOR UPDATE', change):
        with pytest.raises(httpx.ReadTimeout):
            seeded.fleet.at("alerting").client.post(
                f"{ROOT}/{change}/decide",
                json={"deploy": True},
                headers={"Authorization": f"Bearer {reviewer.key}"},
                timeout=2,
            )

    assert _received(seeded) == _alert(seeded, "decided", change, "reviewer", "deployed", 4)


def test_an_alert_type_that_is_off_sends_nothing(seeded: World) -> None:
    change: Final = _propose(seeded, "decisions_only")

    assert _decide(seeded, "reviewer", change, deploy=False, site="decisions_only").status_code == 200

    assert _received(seeded) == _alert(seeded, "decided", change, "reviewer", "rejected")


def test_a_receiver_that_is_down_does_not_change_the_answers(seeded: World) -> None:
    receiver: Final = seeded.fleet.alerts
    assert httpx.post(f"{receiver.url}/alerting", content=b"{}").status_code == 200
    receiver.drain()
    change: Final = _propose(seeded, "unreachable")
    assert _received(seeded) == _alert(seeded, "proposed", change, "owner", "proposed")

    approved: Final = _decide(seeded, "reviewer", change, deploy=True, site="unreachable")

    assert (approved.status_code, approved.json()["status"]) == (200, "deployed")
    assert _received(seeded) == _alert(seeded, "decided", change, "reviewer", "deployed", 4)
    assert tuple(receiver.disconnected.get(timeout=5) for _ in range(2)) == ("/unreachable", "/unreachable")
