"""A member proposes a change to an agent, against a real Postgres."""

from __future__ import annotations

import asyncio
import json
import logging
import socket
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Final
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
import psycopg
import pytest
import pytest_asyncio
from fastapi import FastAPI
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from psycopg.types.json import Jsonb

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry
from litellm.proxy.agent_endpoints.agent_snapshot import (
    AgentSnapshot,
    canonical_json_bytes,
    unseal,
)
from litellm.proxy.agent_endpoints.agent_transaction import transaction
from litellm.proxy.agent_endpoints.agent_versions import hold_live
from litellm.proxy.agent_endpoints.change_refusal import Refused
from litellm.proxy.agent_endpoints.change_request_routes import router
from litellm.proxy.agent_endpoints.proposal_config import proposed
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.utils import PrismaClient
from litellm.repositories.database import Database
from tests.integration._support.agent_database import migrated_database
from tests.integration._support.database_relay import NthStatementDropRelay, plaintext_database_url
from tests.integration._support.prisma_clients import connected_proxy_prisma
from tests.unit.proxy.agent_endpoints.agent_examples import SECRET, agents
from tests.unit.proxy.agent_endpoints.change_request_switch import switch_change_requests

_STALE: Final = "This agent changed. Reload it and review the changes."


@pytest.fixture(scope="module")
def _migrated_database() -> Iterator[str]:
    with migrated_database() as url:
        yield url


@pytest.fixture
def database(_migrated_database: str, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("DATABASE_URL", _migrated_database)
    monkeypatch.delenv("DIRECT_URL", raising=False)
    monkeypatch.setenv("LITELLM_SALT_KEY", "test-only")
    monkeypatch.setattr(proxy_server, "general_settings", {})
    switch_change_requests(monkeypatch, True)
    global_agent_registry.reset_agent_list()
    return _migrated_database


@dataclass(frozen=True)
class Proxy:
    http: httpx.AsyncClient
    client: PrismaClient
    database: str
    team: list[str]

    async def post(self, body: Mapping[str, object]) -> tuple[int, object]:
        # A member's key belongs to the team it proposes for.
        self.team.append(str(body["team_id"]))
        answer: Final = await self.http.post("/v1/change_requests", json=dict(body))
        return answer.status_code, answer.json()


@asynccontextmanager
async def _proxy(database: str, monkeypatch: pytest.MonkeyPatch, through: str | None = None) -> AsyncIterator[Proxy]:
    async with connected_proxy_prisma(through or database) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
        opened: Final = await Database.open(
            client, through or database, None, writer_connections=2, reader_connections=0
        )
        app: Final = FastAPI()
        app.include_router(router)
        team: Final[list[str]] = [""]
        app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
            user_id="alice", user_role=LitellmUserRoles.INTERNAL_USER, team_id=team[-1]
        )
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as http:
                yield Proxy(http, client, database, team)
        finally:
            await opened.aclose()


@pytest_asyncio.fixture(loop_scope="function")
async def proxy(database: str, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Proxy]:
    async with _proxy(database, monkeypatch) as running:
        yield running


def _sql(url: str, query: str, *args: object) -> list[tuple[object, ...]]:
    with psycopg.connect(url) as db:
        cursor = db.execute(query, args)
        return cursor.fetchall() if cursor.description else []


def _resolver(monkeypatch: pytest.MonkeyPatch, when_asked: Callable[[str], None] = lambda _: None) -> None:
    """Every name under ``agents.test`` is a public address, and ``when_asked`` runs while the caller waits for it."""
    real: Final = socket.getaddrinfo

    def answer(host: str, port: int, *args: int, **kwargs: int) -> object:
        if not host.endswith(".agents.test"):
            return real(host, port, *args, **kwargs)
        when_asked(host)
        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("93.184.216.34", port))]

    monkeypatch.setattr(socket, "getaddrinfo", answer)


def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every name is a public address, for tests whose agents are generated."""
    real: Final = socket.getaddrinfo

    def answer(host: str, port: int, *args: int, **kwargs: int) -> object:
        if host in ("localhost", "127.0.0.1"):
            return real(host, port, *args, **kwargs)
        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("93.184.216.34", port))]

    monkeypatch.setattr(socket, "getaddrinfo", answer)


def _moving(team: str, agent: str) -> dict[str, object]:
    return _edit(team, agent, agent_card_params={"url": "https://moved.agents.test/a"})


def _team(url: str) -> str:
    team: Final = f"team-{uuid4().hex}"
    _sql(
        url,
        'INSERT INTO "LiteLLM_TeamTable" (team_id, members_with_roles) VALUES (%s, %s)',
        team,
        Jsonb([{"user_id": "alice", "role": "user"}]),
    )
    return team


def _agent(url: str, *, version: int = 0, params: Mapping[str, object] | None = None) -> str:
    """An agent with no history, as one saved before versions existed."""
    agent_id: Final = str(uuid4())
    _sql(
        url,
        'INSERT INTO "LiteLLM_AgentsTable" (agent_id, agent_name, agent_card_params, litellm_params, created_by, '
        "updated_by, version, updated_at) VALUES (%s, %s, %s, %s, 'maker', 'maker', %s, NOW() AT TIME ZONE 'UTC')",
        agent_id,
        f"agent-{agent_id}",
        Jsonb({"description": "old"}),
        Jsonb(params if params is not None else {"model": "m", "api_key": "hidden-key"}),
        version,
    )
    return agent_id


def _edit(team: str, agent: str, made_from: int = 0, **change: object) -> dict[str, object]:
    return {
        "resource_type": "agent",
        "team_id": team,
        "resource_id": agent,
        "made_from": made_from,
        "change": change or {"agent_card_params": {"description": "new"}},
    }


def _revisions(url: str, agent: str) -> list[tuple[object, ...]]:
    return _sql(
        url,
        'SELECT status, kind, made_from, version FROM "LiteLLM_AgentRevision" WHERE resource_id = %s '
        "ORDER BY created_at, version",
        agent,
    )


def _stored(url: str, revision_id: str) -> AgentSnapshot:
    return unseal(str(_sql(url, 'SELECT config FROM "LiteLLM_AgentRevision" WHERE id = %s', revision_id)[0][0]))


_PROPOSAL: Final = ("proposed", "proposal_edit", 0, None)
_BASELINE: Final = ("deployed", "baseline", None, 0)


@pytest.mark.asyncio
async def test_an_edit_is_stored_encrypted_and_leaves_the_agent_alone(proxy: Proxy) -> None:
    url: Final = proxy.database
    team, agent = _team(url), _agent(url)
    before: Final = _sql(url, 'SELECT to_jsonb(t)::text FROM "LiteLLM_AgentsTable" t WHERE agent_id = %s', agent)
    status, body = await proxy.post(_edit(team, agent))
    assert status == 201, body
    assert isinstance(body, dict)
    shown: Final = {"id", "created_at", "note", "config", "diff", "suggested_change", "current_version", "actions"}
    assert (body["current_version"], body["actions"], body["diff"]) == (0, ["withdraw"], None)
    assert {name: body[name] for name in body if name not in shown} == {
        "resource_type": "agent",
        "resource_id": agent,
        "team_id": team,
        "kind": "proposal_edit",
        "made_from": 0,
        "version": None,
        "restored_from": None,
        "status": "proposed",
        "created_by": "alice",
        "decided_by": None,
        "decided_at": None,
    }
    assert _sql(url, 'SELECT to_jsonb(t)::text FROM "LiteLLM_AgentsTable" t WHERE agent_id = %s', agent) == before
    assert _revisions(url, agent) == [_BASELINE, _PROPOSAL]
    candidate: Final = _stored(url, body["id"])
    assert dict(candidate.agent_card_params or {}) == {"description": "new"}
    assert dict(candidate.litellm_params or {}) == {"model": "m", "api_key": "hidden-key"}
    sealed: Final = str(_sql(url, 'SELECT config FROM "LiteLLM_AgentRevision" WHERE id = %s', body["id"])[0][0])
    assert "hidden-key" not in sealed
    team_created: Final = _sql(
        url,
        "SELECT r.team_created_at = (t.created_at AT TIME ZONE 'UTC') "
        'FROM "LiteLLM_AgentRevision" r JOIN "LiteLLM_TeamTable" t '
        "USING (team_id) WHERE r.id = %s",
        body["id"],
    )
    assert team_created == [(True,)]


@pytest.mark.asyncio
async def test_a_new_agent_is_proposed_without_creating_it(proxy: Proxy) -> None:
    url: Final = proxy.database
    team, name = _team(url), f"new-{uuid4().hex}"
    status, body = await proxy.post({"resource_type": "agent", "team_id": team, "change": {"agent_name": name}})
    assert status == 201, body
    assert isinstance(body, dict)
    assert (body["kind"], body["made_from"]) == ("proposal_create", None)
    assert _sql(url, 'SELECT count(*) FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', body["resource_id"]) == [(0,)]
    assert _stored(url, body["id"]).agent_name == name


@pytest.mark.asyncio
async def test_an_agent_edited_while_off_answers_stale_once_and_then_succeeds(proxy: Proxy) -> None:
    url: Final = proxy.database
    team, agent = _team(url), _agent(url)
    assert (await proxy.post(_edit(team, agent)))[0] == 201
    # A save made while change requests are off changes the agent and records nothing.
    _sql(url, 'UPDATE "LiteLLM_AgentsTable" SET rpm_limit = 4 WHERE agent_id = %s', agent)
    assert await proxy.post(_edit(team, agent)) == (
        409,
        {"detail": {"code": "stale_version", "message": _STALE, "current_version": 1}},
    )
    assert _sql(url, 'SELECT version FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', agent) == [(1,)]
    status, body = await proxy.post(_edit(team, agent, made_from=1))
    assert status == 201, body
    assert isinstance(body, dict)
    assert _stored(url, body["id"]).rpm_limit == 4
    assert [row[:2] for row in _revisions(url, agent)] == [
        ("deployed", "baseline"),
        ("deployed", "admin_edit"),
        ("proposed", "proposal_edit"),
        ("proposed", "proposal_edit"),
    ]


@pytest.mark.asyncio
async def test_an_agent_saved_while_addresses_are_checked_makes_the_proposal_stale(
    proxy: Proxy, monkeypatch: pytest.MonkeyPatch
) -> None:
    url: Final = proxy.database
    team, agent = _team(url), _agent(url, params={"model": "m"})
    asked: Final[list[str]] = []

    def save_meanwhile(host: str) -> None:
        asked.append(host)
        # Fails here if the proposal still held the agent's turn or row.
        with psycopg.connect(url) as db:
            db.execute("SET LOCAL lock_timeout = '1s'")
            db.execute("SELECT pg_advisory_xact_lock(hashtext('litellm_agent'), hashtext(%s))", (agent,))
            db.execute('UPDATE "LiteLLM_AgentsTable" SET rpm_limit = 4 WHERE agent_id = %s', (agent,))

    _resolver(monkeypatch, save_meanwhile)
    assert await proxy.post(_moving(team, agent)) == (
        409,
        {"detail": {"code": "stale_version", "message": _STALE, "current_version": 1}},
    )
    assert asked == ["moved.agents.test"]
    assert [row for row in _revisions(url, agent) if row[0] == "proposed"] == []


@pytest.mark.asyncio
async def test_an_agent_deleted_while_addresses_are_checked_stores_nothing(
    proxy: Proxy, monkeypatch: pytest.MonkeyPatch
) -> None:
    url: Final = proxy.database
    team, agent = _team(url), _agent(url, params={"model": "m"})
    _resolver(monkeypatch, lambda _: _sql(url, 'DELETE FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', agent) and None)
    status, body = await proxy.post(_moving(team, agent))
    assert status in (404, 409), body
    assert [row for row in _revisions(url, agent) if row[0] == "proposed"] == []


@pytest.mark.asyncio
async def test_an_author_removed_while_addresses_are_checked_stores_nothing(
    proxy: Proxy, monkeypatch: pytest.MonkeyPatch
) -> None:
    url: Final = proxy.database
    team, agent = _team(url), _agent(url, params={"model": "m"})
    removal: Final = "UPDATE \"LiteLLM_TeamTable\" SET members_with_roles = '[]' WHERE team_id = %s"

    def remove_meanwhile(_: str) -> None:
        _sql(url, removal, team)

    _resolver(monkeypatch, remove_meanwhile)
    status, body = await proxy.post(_moving(team, agent))
    assert (status, body["detail"]["code"]) == (403, "membership_required")
    assert [row for row in _revisions(url, agent) if row[0] == "proposed"] == []


@pytest.mark.asyncio
async def test_a_refused_address_stores_no_proposal(proxy: Proxy) -> None:
    url: Final = proxy.database
    team, agent = _team(url), _agent(url)
    status, body = await proxy.post(_edit(team, agent, agent_card_params={"url": "http://169.254.169.254/a"}))
    assert status == 400, body
    assert [row for row in _revisions(url, agent) if row[0] == "proposed"] == []


@pytest.mark.asyncio
async def test_only_an_address_the_agent_does_not_already_use_is_looked_up(
    proxy: Proxy, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: Final[list[str]] = []
    _resolver(monkeypatch, asked.append)
    url: Final = proxy.database
    team, agent = _team(url), _agent(url, params={"model": "m"})
    _sql(
        url,
        'UPDATE "LiteLLM_AgentsTable" SET agent_card_params = %s WHERE agent_id = %s',
        Jsonb({"description": "old", "url": "https://stored.agents.test/a"}),
        agent,
    )
    kept: Final = await proxy.post(_edit(team, agent))
    assert (kept[0], asked) == (201, []), kept
    status, body = await proxy.post(_moving(team, agent))
    assert status == 201, body
    assert isinstance(body, dict)
    assert asked == ["moved.agents.test"]
    assert dict(_stored(url, body["id"]).agent_card_params or {})["url"] == "https://moved.agents.test/a"


@pytest.mark.asyncio
async def test_proposals_made_at_once_all_land_on_one_baseline(proxy: Proxy) -> None:
    url: Final = proxy.database
    team, agent = _team(url), _agent(url)
    answers: Final = await asyncio.gather(*(proxy.post(_edit(team, agent)) for _ in range(8)))
    statuses: Final = sorted(status for status, _ in answers)
    stored: Final = _revisions(url, agent)
    assert set(statuses) <= {201, 409, 503}, answers
    assert stored.count(_BASELINE) == 1
    assert stored.count(_PROPOSAL) == statuses.count(201) >= 1
    assert len(stored) == 1 + statuses.count(201)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "lock",
    [
        "SELECT pg_advisory_xact_lock(hashtext('litellm_agent'), hashtext(%s))",
        'SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id = %s FOR UPDATE',
    ],
    ids=["turn", "row"],
)
async def test_a_held_agent_asks_the_caller_to_retry(proxy: Proxy, lock: str) -> None:
    url: Final = proxy.database
    team, agent = _team(url), _agent(url)
    with psycopg.connect(url) as holder:
        holder.execute(lock, (agent,))
        status, body = await proxy.post(_edit(team, agent))
    assert (status, body["detail"]["code"]) == (409, "retry_transaction")
    assert _revisions(url, agent) == []


@pytest.mark.asyncio
async def test_without_a_key_nothing_is_stored(proxy: Proxy, monkeypatch: pytest.MonkeyPatch) -> None:
    url: Final = proxy.database
    team, agent = _team(url), _agent(url)
    monkeypatch.setenv("LITELLM_SALT_KEY", " ")
    status, body = await proxy.post(_edit(team, agent))
    assert (status, body["detail"]["code"]) == (500, "history_key_unavailable")
    assert _revisions(url, agent) == []


@pytest.mark.asyncio
async def test_an_agent_that_cannot_be_read_is_not_proposed_on(proxy: Proxy) -> None:
    url: Final = proxy.database
    team, agent = _team(url), _agent(url)
    _sql(url, 'UPDATE "LiteLLM_AgentsTable" SET kill_switch = \'"not an object"\' WHERE agent_id = %s', agent)
    # The access check reads the row first and fails closed. Holding it on its own names the real reason.
    status, body = await proxy.post(_edit(team, agent))
    assert (status, body["detail"]["code"]) == (503, "access_unavailable")
    held: Final = await transaction(proxy.client, lambda tx: hold_live(tx, agent))
    assert isinstance(held, Refused)
    assert (held.status, held.code) == (409, "unreadable_version")
    assert _revisions(url, agent) == []


@pytest.mark.asyncio
async def test_a_configured_agent_is_read_only(proxy: Proxy, monkeypatch: pytest.MonkeyPatch) -> None:
    team: Final = _team(proxy.database)
    monkeypatch.setattr(global_agent_registry, "config_agent_legacy_ids", {"legacy": "from-config"})
    assert await proxy.post(_edit(team, "from-config")) == (
        400,
        {
            "detail": {
                "code": "read_only_agent",
                "message": "Edit this agent in the proxy configuration.",
                "field": "resource_id",
            }
        },
    )
    assert await proxy.post(_edit(team, str(uuid4()))) == (404, {"detail": "Not Found"})


@asynccontextmanager
async def _cuttable(url: str, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[tuple[NthStatementDropRelay, Proxy]]:
    parts: Final = urlsplit(plaintext_database_url(url))
    assert parts.hostname is not None and parts.port is not None
    relay: Final = NthStatementDropRelay(parts.hostname, parts.port)
    relay.start()
    relayed: Final = parts._replace(netloc=f"{parts.username}:{parts.password}@127.0.0.1:{relay.port}").geturl()
    monkeypatch.setenv("DATABASE_URL", relayed)
    try:
        async with _proxy(url, monkeypatch, relayed) as running:
            yield relay, running
    finally:
        relay.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["create", "edit"])
async def test_a_connection_cut_at_any_statement_stores_no_proposal(
    database: str, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    team, agent = _team(database), _agent(database)
    body: Final = (
        _edit(team, agent)
        if kind == "edit"
        else {"resource_type": "agent", "team_id": team, "change": {"agent_name": f"new-{uuid4().hex}"}}
    )
    proposals: Final = "SELECT count(*) FROM \"LiteLLM_AgentRevision\" WHERE status = 'proposed' AND team_id = %s"
    live: Final = "SELECT (to_jsonb(t) - 'version')::text FROM \"LiteLLM_AgentsTable\" t WHERE agent_id = %s"
    before: Final = _sql(database, live, agent)
    async with _cuttable(database, monkeypatch) as (relay, cut):
        answered: Final[list[tuple[int, str]]] = []
        stored = 0  # rebind-ok: counts the proposals that landed across the cuts
        for statement in range(1, 80):
            monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
            relay.arm_at(statement)
            status, answer = await cut.post(body)
            if status == 201:
                stored += 1
                if not relay.dropped.is_set():
                    break
                continue  # the team read retries a lost connection once, as main's does
            assert relay.dropped.is_set(), (statement, answer)
            answered.append((status, answer["detail"]["code"]))
            assert _sql(database, proposals, team) == [(stored,)], (statement, answered)
            assert _sql(database, live, agent) == before
        assert not relay.dropped.is_set()
    assert set(answered) <= {(503, "store_unavailable"), (503, "membership_unavailable"), (503, "access_unavailable")}
    assert len(answered) >= (8 if kind == "edit" else 4), answered
    assert _sql(database, proposals, team) == [(stored,)]


@pytest.mark.parametrize("kind", ["create", "edit"])
def test_no_answer_and_no_log_holds_a_stored_secret(
    database: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, kind: str
) -> None:
    caplog.set_level(logging.DEBUG)

    _offline(monkeypatch)

    async def one(snapshot: AgentSnapshot, change: Mapping[str, object]) -> None:
        caplog.clear()
        async with _proxy(database, monkeypatch) as running:
            team: Final = _team(database)
            columns: Final = json.loads(canonical_json_bytes(snapshot))
            agent: Final = _agent(database)
            _sql(
                database,
                'UPDATE "LiteLLM_AgentsTable" SET litellm_params = %s, static_headers = %s, agent_card_params = %s '
                "WHERE agent_id = %s",
                Jsonb(columns.get("litellm_params")),
                Jsonb(columns.get("static_headers")),
                Jsonb(columns.get("agent_card_params") or {}),
                agent,
            )
            sent: Final = (
                _edit(team, agent, **change)
                if kind == "edit"
                else {"resource_type": "agent", "team_id": team, "change": {"agent_name": f"a-{uuid4().hex}", **change}}
            )
            running.team.append(team)
            answer: Final = await running.http.post("/v1/change_requests", json=sent)
            assert answer.status_code in (201, 400, 413), answer.text
            stored: Final = [row for row in _revisions(database, agent) if row[0] == "proposed"]
            if kind == "edit":
                assert len(stored) == (answer.status_code == 201)
            assert SECRET not in answer.text
            assert [
                (record.name, record.filename, record.lineno)
                for record in caplog.records
                if SECRET in record.getMessage() and record.name != "prisma.engine.http"
            ] == []

    changes: Final = st.sampled_from(
        (
            {"agent_card_params": {"description": "new"}},
            {"static_headers": {"X-Public": "yes"}},
            {"litellm_params": {"model": "other"}},
            {"litellm_params": {"api_key": "REDACTED_BY_LITELM"}},
            {"litellm_params": {"unheard_of": 1}},
            {"agent_card_params": {"url": "not a url"}},
            {"kill_switch": None},
            {"nonsense": 1},
        )
    )

    @settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(snapshot=agents.filter(lambda a: SECRET in json.dumps(a.columns(), default=str)), change=changes)
    def check(snapshot: AgentSnapshot, change: Mapping[str, object]) -> None:
        asyncio.run(one(snapshot, change))

    check()


def test_what_is_stored_is_what_the_change_applies_to(database: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _offline(monkeypatch)

    async def one(description: str) -> None:
        async with _proxy(database, monkeypatch) as running:
            team, agent = _team(database), _agent(database)
            change: Final = {"agent_card_params": {"description": description}}
            status, body = await running.post(_edit(team, agent, **change))
            proposals: Final = [row for row in _revisions(database, agent) if row[0] == "proposed"]
            base: Final = _sql(
                database,
                'SELECT config FROM "LiteLLM_AgentRevision" WHERE resource_id = %s AND version = 0',
                agent,
            )
            expected: Final = proposed(unseal(str(base[0][0])), change, agent_id=agent, proxy_url="http://proxy/")
            if status == 201:
                assert isinstance(body, dict)
                assert _stored(database, body["id"]) == expected
                assert len(proposals) == 1
            else:
                assert proposals == []

    @settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(description=st.text(max_size=40))
    def check(description: str) -> None:
        asyncio.run(one(description))

    check()
