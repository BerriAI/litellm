"""Reading a proposed change and withdrawing it, against a real Postgres."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Final
from urllib.parse import urlsplit
from uuid import uuid4

import httpx2 as httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from hypothesis import HealthCheck, given, settings

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot, seal
from litellm.proxy.agent_endpoints.agent_transaction import transaction
from litellm.proxy.agent_endpoints.agent_versions import config_at
from litellm.proxy.agent_endpoints.change_request_routes import router
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.repositories.database import Database
from tests.integration._support.database_relay import NthStatementDropRelay, plaintext_database_url
from tests.integration._support.prisma_clients import connected_proxy_prisma
from tests.integration.management.test_agent_propose_real_io import (
    _agent,
    _edit,
    _migrated_database,  # noqa: F401  # pytest finds the fixture by name
    _sql,
    _team,
    database,  # noqa: F401  # pytest finds the fixture by name
)
from tests.unit.proxy.agent_endpoints.agent_examples import SECRET, agents

_REVIEWER: Final = ("root", LitellmUserRoles.PROXY_ADMIN)
_AUTHOR: Final = ("alice", LitellmUserRoles.INTERNAL_USER)
_PEER: Final = ("bob", LitellmUserRoles.INTERNAL_USER)
_STATE: Final = 'SELECT status, decided_by, decided_at FROM "LiteLLM_AgentRevision" WHERE id = %s'


@dataclass
class Caller:
    user: tuple[str | None, LitellmUserRoles]
    team: str | None = None


@dataclass(frozen=True)
class Proxy:
    http: httpx.AsyncClient
    database: str
    caller: Caller = field(default_factory=lambda: Caller(_AUTHOR))

    async def send(self, user: tuple[str | None, LitellmUserRoles], method: str, path: str) -> tuple[int, object]:
        self.caller.user = user
        answer: Final = await self.http.request(method, f"/v1/change_requests/{path}")
        return answer.status_code, answer.json()

    async def proposed(self, **change: object) -> dict[str, object]:
        team, agent = _team(self.database), _agent(self.database, params={"model": "m", "api_key": "hidden-key"})
        self.caller.user, self.caller.team = _AUTHOR, team
        answer: Final = await self.http.post("/v1/change_requests", json=_edit(team, agent, **change))
        assert answer.status_code == 201, answer.text
        return answer.json()


@asynccontextmanager
async def _proxy(url: str, monkeypatch: pytest.MonkeyPatch, through: str | None = None) -> AsyncIterator[Proxy]:
    async with connected_proxy_prisma(through or url) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
        opened: Final = await Database.open(client, through or url, None, writer_connections=2, reader_connections=0)
        app: Final = FastAPI()
        app.include_router(router)
        caller: Final = Caller(_AUTHOR)
        app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
            user_id=caller.user[0], user_role=caller.user[1], team_id=caller.team
        )
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as http:
                yield Proxy(http, url, caller)
        finally:
            await opened.aclose()


@pytest_asyncio.fixture(loop_scope="function")
async def proxy(database: str, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Proxy]:  # noqa: F811
    async with _proxy(database, monkeypatch) as running:
        yield running


@pytest.mark.asyncio
async def test_each_person_sees_their_part_of_a_proposal(proxy: Proxy) -> None:
    made: Final = await proxy.proposed()
    change: Final = str(made["id"])
    # An author without a user row reads what was proposed under their ID.
    assert _sql(proxy.database, 'SELECT COUNT(*) FROM "LiteLLM_UserTable" WHERE user_id = %s', "alice") == [(0,)]
    status, own = await proxy.send(_AUTHOR, "GET", change)
    assert status == 200 and isinstance(own, dict)
    assert own == made
    assert own["actions"] == ["withdraw"]
    assert own["diff"] is None
    assert own["config"]["agent_card_params"] == {"description": "new"}
    status, reviewed = await proxy.send(_REVIEWER, "GET", change)
    assert status == 200 and isinstance(reviewed, dict)
    assert reviewed["actions"] == ["deploy", "reject"]
    assert list(reviewed["diff"]["changed_public_fields"]) == ["agent_card_params.description"]
    assert "hidden-key" not in json.dumps((own, reviewed))
    unknown: Final = await proxy.send(_PEER, "GET", str(uuid4()))
    assert await proxy.send(_PEER, "GET", change) == unknown
    assert await proxy.send(_PEER, "POST", f"{change}/withdraw") == unknown
    assert unknown[0] == 404
    assert _sql(proxy.database, _STATE, change) == [("proposed", None, None)]


@pytest.mark.asyncio
async def test_an_author_is_not_shown_what_the_agents_api_keeps_from_members(proxy: Proxy) -> None:
    made: Final = await proxy.proposed()
    _sql(
        proxy.database,
        'UPDATE "LiteLLM_AgentRevision" SET config = %s WHERE id = %s',
        seal(AgentSnapshot.from_mapping({"agent_name": "a", "static_headers": {"X-Internal": "v"}})),
        made["id"],
    )
    _sql(
        proxy.database,
        'UPDATE "LiteLLM_AgentRevision" SET config = %s WHERE resource_id = %s AND version = 0',
        seal(AgentSnapshot.from_mapping({"agent_name": "a", "static_headers": {"X-Internal": "v"}})),
        made["resource_id"],
    )
    _, own = await proxy.send(_AUTHOR, "GET", str(made["id"]))
    _, reviewed = await proxy.send(_REVIEWER, "GET", str(made["id"]))
    assert "static_headers" not in own["config"]
    assert list(reviewed["config"]["static_headers"]) == ["X-Internal"]


@pytest.mark.asyncio
async def test_a_rejected_proposal_is_suggested_back_to_its_author(proxy: Proxy) -> None:
    made: Final = await proxy.proposed()
    _sql(
        proxy.database,
        "UPDATE \"LiteLLM_AgentRevision\" SET status = 'rejected', decided_by = 'root', decided_at = NOW(), "
        "note = 'Please revise' WHERE id = %s",
        made["id"],
    )
    _, own = await proxy.send(_AUTHOR, "GET", str(made["id"]))
    assert (own["note"], own["current_version"], own["actions"]) == ("Please revise", 0, [])
    assert own["suggested_change"] == {"agent_card_params": {"description": "new"}}


@pytest.mark.asyncio
async def test_a_deletion_has_no_configuration(proxy: Proxy) -> None:
    made: Final = await proxy.proposed()
    agent_id: Final = str(made["resource_id"])
    _sql(
        proxy.database,
        'INSERT INTO "LiteLLM_AgentRevision" (id, resource_id, kind, made_from, version, status, created_by, '
        "decided_by, decided_at) VALUES (%s, %s, 'delete', 0, 1, 'deployed', 'root', 'root', NOW())",
        str(uuid4()),
        agent_id,
    )
    client: Final = proxy_server.prisma_client
    assert client is not None
    assert await transaction(client, lambda tx: config_at(tx, agent_id, 1)) is None
    assert await transaction(client, lambda tx: config_at(tx, agent_id, 7)) is None


@pytest.mark.asyncio
async def test_history_rows_are_read_by_admins_and_never_withdrawn(proxy: Proxy) -> None:
    made: Final = await proxy.proposed()
    baseline: Final = str(
        _sql(
            proxy.database,
            "SELECT id FROM \"LiteLLM_AgentRevision\" WHERE resource_id = %s AND kind = 'baseline'",
            made["resource_id"],
        )[0][0]
    )
    status, body = await proxy.send(_REVIEWER, "GET", baseline)
    assert status == 200 and isinstance(body, dict)
    assert (body["kind"], body["actions"], body["diff"], body["current_version"]) == ("baseline", [], None, None)
    assert "hidden-key" not in json.dumps(body)
    assert (await proxy.send(_REVIEWER, "POST", f"{baseline}/withdraw"))[0] == 404
    assert (await proxy.send(_AUTHOR, "GET", baseline))[0] == 404


@pytest.mark.asyncio
async def test_a_reused_user_id_does_not_inherit_proposals(proxy: Proxy) -> None:
    made: Final = await proxy.proposed()
    _sql(
        proxy.database,
        'INSERT INTO "LiteLLM_UserTable" (user_id, created_at) VALUES (%s, %s) '
        "ON CONFLICT (user_id) DO UPDATE SET created_at = EXCLUDED.created_at",
        "alice",
        "2999-01-01",
    )
    try:
        assert (await proxy.send(_AUTHOR, "GET", str(made["id"])))[0] == 404
        assert (await proxy.send(_AUTHOR, "POST", f"{made['id']}/withdraw"))[0] == 404
    finally:
        _sql(proxy.database, 'DELETE FROM "LiteLLM_UserTable" WHERE user_id = %s', "alice")


@pytest.mark.asyncio
async def test_an_admin_with_an_authors_reused_id_may_withdraw_and_not_deploy(proxy: Proxy) -> None:
    made: Final = await proxy.proposed()
    admin: Final = ("alice", LitellmUserRoles.PROXY_ADMIN)
    _sql(
        proxy.database,
        'INSERT INTO "LiteLLM_UserTable" (user_id, created_at) VALUES (%s, %s) '
        "ON CONFLICT (user_id) DO UPDATE SET created_at = EXCLUDED.created_at",
        "alice",
        "2999-01-01",
    )
    try:
        status, seen = await proxy.send(admin, "GET", str(made["id"]))
        assert status == 200 and seen["actions"] == ["withdraw"], seen
        assert (await proxy.send(admin, "POST", f"{made['id']}/withdraw"))[0] == 200
    finally:
        _sql(proxy.database, 'DELETE FROM "LiteLLM_UserTable" WHERE user_id = %s', "alice")


@pytest.mark.asyncio
async def test_a_proposal_is_withdrawn_once_by_its_author(proxy: Proxy) -> None:
    made: Final = await proxy.proposed()
    change: Final = str(made["id"])
    status, refused = await proxy.send(_REVIEWER, "POST", f"{change}/withdraw")
    assert status == 403 and refused["detail"]["code"] == "wrong_actor"
    status, body = await proxy.send(_AUTHOR, "POST", f"{change}/withdraw")
    assert status == 200 and isinstance(body, dict), body
    assert (body["status"], body["decided_by"], body["actions"]) == ("withdrawn", "alice", [])
    decided: Final = _sql(proxy.database, _STATE, change)
    status, again = await proxy.send(_AUTHOR, "POST", f"{change}/withdraw")
    assert status == 409 and again["detail"]["code"] == "already_decided"
    assert _sql(proxy.database, _STATE, change) == decided


@pytest.mark.asyncio
async def test_a_stale_proposal_offers_no_deploy_and_suggests_itself_to_its_author(proxy: Proxy) -> None:
    made: Final = await proxy.proposed()
    _sql(proxy.database, 'UPDATE "LiteLLM_AgentsTable" SET version = 9 WHERE agent_id = %s', made["resource_id"])
    _, own = await proxy.send(_AUTHOR, "GET", str(made["id"]))
    _, reviewed = await proxy.send(_REVIEWER, "GET", str(made["id"]))
    assert (own["current_version"], own["suggested_change"]) == (
        9,
        {"agent_card_params": {"description": "new"}},
    )
    assert (reviewed["actions"], reviewed["suggested_change"]) == (["reject"], None)


@pytest.mark.asyncio
@pytest.mark.parametrize("damaged", ["proposal", "base"])
async def test_an_unreadable_side_gives_no_diff_and_can_still_be_withdrawn(proxy: Proxy, damaged: str) -> None:
    made: Final = await proxy.proposed()
    where: Final = "id = %s" if damaged == "proposal" else "resource_id = %s AND version = 0"
    _sql(
        proxy.database,
        f"UPDATE \"LiteLLM_AgentRevision\" SET config = 'damaged' WHERE {where}",
        made["id" if damaged == "proposal" else "resource_id"],
    )
    status, reviewed = await proxy.send(_REVIEWER, "GET", str(made["id"]))
    assert status == 200 and (reviewed["diff"], reviewed["actions"]) == (None, ["reject"]), reviewed
    status, own = await proxy.send(_AUTHOR, "GET", str(made["id"]))
    assert status == 200 and (own["config"], own["diff"], own["suggested_change"]) == (None, None, None), own
    assert (await proxy.send(_AUTHOR, "POST", f"{made['id']}/withdraw"))[0] == 200


async def _statuses_of_two_withdrawals_at_once(proxy: Proxy) -> list[int]:
    change: Final = str((await proxy.proposed())["id"])
    proxy.caller.user = _AUTHOR
    path: Final = f"/v1/change_requests/{change}/withdraw"
    answers: Final = await asyncio.gather(proxy.http.post(path), proxy.http.post(path))
    return sorted(answer.status_code for answer in answers)


@pytest.mark.asyncio
async def test_two_withdrawals_at_once_give_one_success(proxy: Proxy) -> None:
    for _ in range(10):
        assert await _statuses_of_two_withdrawals_at_once(proxy) == [200, 409]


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
@pytest.mark.parametrize(
    ("method", "suffix", "user"),
    [("GET", "", _AUTHOR), ("GET", "", _REVIEWER), ("POST", "/withdraw", _AUTHOR)],
    ids=["read-own", "read-reviewer", "withdraw"],
)
async def test_a_connection_cut_at_any_statement_changes_nothing(
    database: str,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    suffix: str,
    user: tuple[str, LitellmUserRoles],
) -> None:
    async with _cuttable(database, monkeypatch) as (relay, cut):
        change: Final = str((await cut.proposed())["id"])
        answered: Final[list[tuple[int, str]]] = []
        for statement in range(1, 60):
            relay.arm_at(statement)
            status, answer = await cut.send(user, method, change + suffix)
            if status == 200:
                break
            assert relay.dropped.is_set(), (statement, answer)
            answered.append((status, answer["detail"]["code"]))
            assert _sql(database, _STATE, change) == [("proposed", None, None)], (statement, answered)
        assert status == 200 and not relay.dropped.is_set(), answered
    assert set(answered) == {(503, "store_unavailable")}
    assert len(answered) >= 2, answered


@pytest.mark.parametrize("user", [_AUTHOR, _REVIEWER], ids=["author", "reviewer"])
def test_no_stored_secret_is_ever_read_back(
    database: str,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    user: tuple[str, LitellmUserRoles],
) -> None:
    async def one(base: AgentSnapshot, proposal: AgentSnapshot) -> None:
        async with _proxy(database, monkeypatch) as running:
            made: Final = await running.proposed()
            for where, key, snapshot in (
                ("id = %s", made["id"], proposal),
                ("version = 0 AND resource_id = %s", made["resource_id"], base),
            ):
                _sql(database, f'UPDATE "LiteLLM_AgentRevision" SET config = %s WHERE {where}', seal(snapshot), key)
            status, body = await running.send(user, "GET", str(made["id"]))
            assert status == 200, body
            assert SECRET not in json.dumps(body)

    @settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(base=agents, proposal=agents)
    def check(base: AgentSnapshot, proposal: AgentSnapshot) -> None:
        asyncio.run(one(base, proposal))

    check()
