import asyncio
import os
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from itertools import product
from typing import Final, ParamSpec, TypeVar
from urllib.parse import urlsplit, urlunsplit

import psycopg
import pytest
from fastapi import HTTPException
from pydantic import JsonValue, TypeAdapter

from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH, REDACTED_BY_LITELM_STRING
from litellm.proxy import proxy_server
from litellm.proxy._types import (
    LiteLLM_ObjectPermissionTable,
    LiteLLM_TeamTable,
    LitellmUserRoles,
    Member,
    UserAPIKeyAuth,
)
from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
from litellm.proxy.change_requests import agent_resource
from litellm.proxy.change_requests.agent_resource import AgentResource
from litellm.proxy.change_requests.engine import ChangeRequests
from litellm.proxy.change_requests.types import Proposal, ProposeRequest, Refusal
from litellm.proxy.utils import PrismaClient
from litellm.types.agents import AgentCard
from tests.integration._support.database import read_rows, write_rows
from tests.integration._support.prisma_clients import connected_proxy_prisma

BASE_URL: Final = "http://gateway.example/"
TEAM: Final = f"team-{uuid.uuid4().hex}"
CARD: Final[AgentCard] = {"name": "Agent", "url": "https://93.184.215.14/a2a", "protocolVersion": "1.0"}
CARD_JSON: Final = TypeAdapter(dict[str, JsonValue]).validate_python(CARD)
ANA: Final = UserAPIKeyAuth(user_id="ana", team_id=TEAM)
BEN: Final = UserAPIKeyAuth(user_id="ben", team_id=TEAM)
ADMIN: Final = UserAPIKeyAuth(user_id="root", user_role=LitellmUserRoles.PROXY_ADMIN)
VIEWER: Final = UserAPIKeyAuth(user_id="viewer", user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY)
_T = TypeVar("_T")
_P = ParamSpec("_P")


async def _team(team_id: str) -> LiteLLM_TeamTable | None:
    return LiteLLM_TeamTable(
        team_id=team_id, members_with_roles=[Member(user_id="ana", role="user"), Member(user_id="ben", role="user")]
    )


@asynccontextmanager
async def _engine(
    monkeypatch: pytest.MonkeyPatch, *, single_connection: bool = False
) -> AsyncGenerator[tuple[ChangeRequests, PrismaClient], None]:
    parts: Final = urlsplit(os.environ["DATABASE_URL"])
    query: Final = "&".join(filter(None, (parts.query, "connection_limit=1" if single_connection else "")))
    async with connected_proxy_prisma(urlunsplit(parts._replace(query=query))) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        write_rows(
            'INSERT INTO "LiteLLM_TeamTable" (team_id, members_with_roles) VALUES (%s, %s)',
            (TEAM, '[{"user_id":"ana","role":"user"},{"user_id":"ben","role":"user"}]'),
        )
        try:
            yield ChangeRequests(client, {"agent": AgentResource(client)}, _team), client
        finally:
            write_rows('DELETE FROM "LiteLLM_TeamTable" WHERE team_id = %s', (TEAM,))


def _create(name: str, *, api_key: str | None = None) -> ProposeRequest:
    return ProposeRequest(
        resource_type="agent",
        change={
            "agent_name": name,
            "agent_card_params": CARD_JSON,
            "litellm_params": {"model": "a2a/upstream", **({} if api_key is None else {"api_key": api_key})},
        },
    )


async def _proposed(engine: ChangeRequests, caller: UserAPIKeyAuth, request: ProposeRequest) -> Proposal:
    proposal: Final = await engine.propose(caller, request, BASE_URL)
    assert isinstance(proposal, Proposal), proposal
    return proposal


def _stored_params(proposal: Proposal) -> Mapping[str, JsonValue]:
    stored: Final = read_rows('SELECT config FROM "LiteLLM_ResourceVersion" WHERE id = %s', (proposal.id,))
    config: Final = stored[0]["config"]
    assert isinstance(config, dict)
    params: Final = config["litellm_params"]
    assert isinstance(params, dict)
    return params


async def _lock_after_write(
    client: PrismaClient, engine: ChangeRequests, call: Callable[[], Awaitable[_T]], *, insert: bool = False
) -> _T:
    from unittest.mock import Mock

    with psycopg.connect(os.environ["DATABASE_URL"]) as holder, pytest.MonkeyPatch.context() as patch:
        _ = holder.execute("SET LOCAL lock_timeout = '5s'")

        def lock_after(action: Callable[_P, Awaitable[object]]) -> Callable[_P, Awaitable[object]]:
            async def locked_after(*args: _P.args, **kwargs: _P.kwargs) -> object:
                result: Final = await action(*args, **kwargs)
                _ = holder.execute('LOCK TABLE "LiteLLM_ResourceVersion" IN ACCESS EXCLUSIVE MODE')
                return result

            return locked_after

        writer: Final = client.writer_db
        if insert:
            patch.setattr(writer, "query_raw", lock_after(writer.query_raw))
        else:
            actions: Final = writer.litellm_resourceversion
            versions: Final = Mock(wraps=actions)
            versions.update_many = lock_after(actions.update_many)
            patch.setattr(engine, "_versions", versions)
        answer: Final = await call()
        assert holder.execute(
            "SELECT 1 FROM pg_locks WHERE pid = pg_backend_pid() AND mode = 'AccessExclusiveLock' AND granted"
        ).fetchone() == (1,)
        return answer


@pytest.mark.asyncio
async def test_read_only_writer_refuses_changes_and_leaves_the_proposal_open(monkeypatch: pytest.MonkeyPatch) -> None:
    async with _engine(monkeypatch, single_connection=True) as (engine, client):
        proposal: Final = await _proposed(engine, ANA, _create(str(uuid.uuid4())))
        await client.writer_db.execute_raw("SET default_transaction_read_only = on")
        refused: Final = Refusal(status_code=503, detail="The change request database is read-only")
        assert await engine.propose(ANA, _create(str(uuid.uuid4())), BASE_URL) == refused
        assert await engine.reject(ADMIN, proposal.id, "declined", BASE_URL) == refused
        assert await engine.withdraw(ANA, proposal.id, BASE_URL) == refused
        assert await engine.get(ANA, proposal.id, BASE_URL) == proposal
        await client.writer_db.execute_raw("RESET default_transaction_read_only")
        rejected: Final = await engine.reject(ADMIN, proposal.id, "declined", BASE_URL)
        assert isinstance(rejected, Proposal) and rejected.status == "rejected"


@pytest.mark.asyncio
async def test_a_write_that_times_out_on_a_lock_changes_nothing_and_can_be_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name: Final = f"cr-locked-{uuid.uuid4().hex}"
    named: Final = """SELECT id FROM "LiteLLM_ResourceVersion" WHERE config->>'agent_name' = %s"""
    async with _engine(monkeypatch, single_connection=True) as (engine, client):
        proposal: Final = await _proposed(engine, ANA, _create(str(uuid.uuid4())))
        await client.writer_db.execute_raw("SET lock_timeout = '200ms'")
        busy: Final = Refusal(status_code=503, detail="The change request database is busy")
        with psycopg.connect(os.environ["DATABASE_URL"]) as holder:
            _ = holder.execute("SET LOCAL lock_timeout = '5s'")
            _ = holder.execute('LOCK TABLE "LiteLLM_ResourceVersion" IN SHARE MODE')
            assert await engine.propose(ANA, _create(name), BASE_URL) == busy
            assert await engine.reject(ADMIN, proposal.id, "declined", BASE_URL) == busy
            assert await engine.withdraw(ANA, proposal.id, BASE_URL) == busy
            assert await engine.get(ANA, proposal.id, BASE_URL) == proposal
            _ = holder.execute('LOCK TABLE "LiteLLM_ResourceVersion" IN ACCESS EXCLUSIVE MODE')
            assert await engine.get(ANA, proposal.id, BASE_URL) == busy
            assert await engine.reject(ADMIN, proposal.id, "declined", BASE_URL) == busy
            assert await engine.withdraw(ANA, proposal.id, BASE_URL) == busy
            with pytest.raises(HTTPException) as unavailable:
                await engine.list(ANA, None, BASE_URL)
            assert (unavailable.value.status_code, unavailable.value.detail) == (503, busy.detail)
        assert read_rows(named, (name,)) == []
        retried: Final = await _proposed(engine, ANA, _create(name))
        withdrawn: Final = await engine.withdraw(ANA, proposal.id, BASE_URL)
    assert isinstance(withdrawn, Proposal) and withdrawn.status == "withdrawn"
    assert read_rows(named, (name,)) == [{"id": retried.id}]


@pytest.mark.asyncio
async def test_a_committed_change_is_answered_even_when_the_table_is_then_locked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name: Final = f"cr-answered-{uuid.uuid4().hex}"
    async with _engine(monkeypatch, single_connection=True) as (engine, client):
        to_reject: Final = await _proposed(engine, ANA, _create(str(uuid.uuid4())))
        to_withdraw: Final = await _proposed(engine, ANA, _create(str(uuid.uuid4())))
        await client.writer_db.execute_raw("SET lock_timeout = '200ms'")
        answers: Final = (
            await _lock_after_write(client, engine, lambda: engine.propose(ANA, _create(name), BASE_URL), insert=True),
            await _lock_after_write(client, engine, lambda: engine.reject(ADMIN, to_reject.id, "declined", BASE_URL)),
            await _lock_after_write(client, engine, lambda: engine.withdraw(ANA, to_withdraw.id, BASE_URL)),
        )
        created: Final = read_rows(
            """SELECT id FROM "LiteLLM_ResourceVersion" WHERE config->>'agent_name' = %s""", (name,)
        )
        assert len(created) == 1, f"one proposal per committed create: {created}"
        stored: Final = (
            await engine.get(ANA, str(created[0]["id"]), BASE_URL),
            await engine.get(ADMIN, to_reject.id, BASE_URL),
            await engine.get(ANA, to_withdraw.id, BASE_URL),
        )
    assert answers == stored
    assert [getattr(proposal, "status", None) for proposal in stored] == ["proposed", "rejected", "withdrawn"]


@pytest.mark.asyncio
async def test_proposal_creation_uses_utc_in_a_non_utc_session(monkeypatch: pytest.MonkeyPatch) -> None:
    async with _engine(monkeypatch, single_connection=True) as (engine, client):
        await client.writer_db.execute_raw("SET TIME ZONE 'Asia/Kolkata'")
        start: Final = read_rows("SELECT now()::text AS instant", ())[0]["instant"]
        proposal: Final = await _proposed(engine, ANA, _create(str(uuid.uuid4())))
        assert read_rows(
            """SELECT created_at BETWEEN (%s::timestamptz AT TIME ZONE 'UTC')::timestamp(3)
                                     AND (now() AT TIME ZONE 'UTC')::timestamp(3) AS in_utc
               FROM "LiteLLM_ResourceVersion" WHERE id = %s""",
            (str(start), proposal.id),
        ) == [{"in_utc": True}]


@pytest.mark.asyncio
async def test_a_team_member_proposes_a_create(monkeypatch: pytest.MonkeyPatch) -> None:
    name: Final = f"cr-create-{uuid.uuid4().hex}"
    async with _engine(monkeypatch) as (engine, _):
        proposal: Final = await _proposed(engine, ANA, _create(name))
    assert (proposal.status, proposal.made_from, proposal.version, proposal.out_of_date) == ("proposed", 0, None, False)
    assert proposal.is_create
    assert (proposal.team_id, proposal.created_by, proposal.decided_by) == (TEAM, "ana", None)
    assert proposal.config is not None
    assert proposal.config["agent_name"] == name
    assert uuid.UUID(proposal.resource_id)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "value",
    [
        "test\x00value",
        {"test\x00key": []},
        "test\ud800value",
        {"test\udfffkey": []},
        -(2**63) - 1,
        2**64,
        float("inf"),
        float("nan"),
    ],
)
async def test_a_change_that_cannot_round_trip_creates_no_proposal(
    monkeypatch: pytest.MonkeyPatch, value: JsonValue
) -> None:
    name: Final = f"cr-invalid-{uuid.uuid4().hex}"
    request: Final = ProposeRequest(
        resource_type="agent",
        change={"agent_name": name, "agent_card_params": CARD_JSON, "litellm_params": {"metadata": [value]}},
    )
    async with _engine(monkeypatch) as (engine, _):
        refused: Final = await engine.propose(ANA, request, BASE_URL)
    assert isinstance(refused, Refusal) and refused.status_code == 400
    assert read_rows("""SELECT id FROM "LiteLLM_ResourceVersion" WHERE config->>'agent_name' = %s""", (name,)) == []


@pytest.mark.asyncio
async def test_a_change_preserves_integer_limits_and_literal_escape_text(monkeypatch: pytest.MonkeyPatch) -> None:
    params: Final[dict[str, JsonValue]] = {
        "metadata": {r"\u0000": [-(2**63), 2**64 - 1, r"\u0000", "\U00010400", True, None, 1.25]}
    }
    request: Final = ProposeRequest(
        resource_type="agent",
        change={
            "agent_name": f"cr-limits-{uuid.uuid4().hex}",
            "agent_card_params": CARD_JSON,
            "litellm_params": params,
        },
    )
    async with _engine(monkeypatch) as (engine, _):
        proposal: Final = await _proposed(engine, ANA, request)
        assert await engine.get(ANA, proposal.id, BASE_URL) == proposal
    assert _stored_params(proposal) == params


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["proposal", "agent"])
@pytest.mark.parametrize("missing", ["missing\x00id", "missing\ud800id"])
async def test_an_invalid_id_is_not_found(monkeypatch: pytest.MonkeyPatch, kind: str, missing: str) -> None:
    async with _engine(monkeypatch) as (engine, _):
        result: Final = (
            await engine.get(ADMIN, missing, BASE_URL)
            if kind == "proposal"
            else await engine.propose(
                ANA, ProposeRequest(resource_type="agent", resource_id=missing, change=None), BASE_URL
            )
        )
        assert isinstance(result, Refusal) and result.status_code == 404, result
        assert result.detail == ("Change request not found" if kind == "proposal" else "Resource not found")


@pytest.mark.asyncio
@pytest.mark.parametrize("team_id", ["test\x00team", "test\udfffteam"])
async def test_invalid_team_id_cannot_create_a_proposal(monkeypatch: pytest.MonkeyPatch, team_id: str) -> None:
    name: Final = f"cr-invalid-team-{uuid.uuid4().hex}"
    async with _engine(monkeypatch) as (engine, _):
        result: Final = await engine.propose(ANA.model_copy(update={"team_id": team_id}), _create(name), BASE_URL)
        assert isinstance(result, Refusal) and result.status_code == 400
        assert not read_rows("SELECT id FROM \"LiteLLM_ResourceVersion\" WHERE config->>'agent_name' = %s", (name,))


@pytest.mark.asyncio
@pytest.mark.parametrize("note", ["test\x00note", "test\udfffnote"])
async def test_an_invalid_rejection_note_leaves_the_proposal_open_for_retry(
    monkeypatch: pytest.MonkeyPatch, note: str
) -> None:
    async with _engine(monkeypatch) as (engine, _):
        proposal: Final = await _proposed(engine, ANA, _create(f"cr-note-{uuid.uuid4().hex}"))
        refused: Final = await engine.reject(ADMIN, proposal.id, note, BASE_URL)
        assert isinstance(refused, Refusal) and refused.status_code == 400
        assert await engine.get(ANA, proposal.id, BASE_URL) == proposal
        rejected: Final = await engine.reject(ADMIN, proposal.id, r"test\u0000note", BASE_URL)
        assert isinstance(rejected, Proposal)
        assert (rejected.status, rejected.note) == ("rejected", r"test\u0000note")


@pytest.mark.asyncio
async def test_proposal_keeps_the_deepest_setting_the_agent_writer_can_store(monkeypatch: pytest.MonkeyPatch) -> None:
    value: JsonValue = "leaf"
    for _ in range(DEFAULT_MAX_RECURSE_DEPTH - 1):
        value = [value]
    params: Final[dict[str, JsonValue]] = {"model": "a2a/upstream", "metadata": value}
    request: Final = ProposeRequest(
        resource_type="agent",
        change={"agent_name": f"cr-depth-{uuid.uuid4().hex}", "agent_card_params": CARD_JSON, "litellm_params": params},
    )
    async with _engine(monkeypatch) as (engine, _):
        proposal: Final = await _proposed(engine, ANA, request)
    assert _stored_params(proposal) == params


@pytest.mark.asyncio
async def test_deep_deployed_settings_do_not_block_proposal_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    registry: Final = AgentRegistry()
    name: Final = f"deep-{uuid.uuid4().hex}"
    params: Final = '{"metadata":' + '{"setting":' * 126 + '"retained"' + "}" * 127
    async with _engine(monkeypatch) as (engine, client):
        agent: Final = await registry.add_agent_to_db(
            {"agent_name": name, "agent_card_params": CARD}, client, created_by="root"
        )
        edit: Final = ProposeRequest(resource_type="agent", resource_id=agent.agent_id, change={"agent_name": "edited"})
        pending: Final = await _proposed(engine, ANA, edit)
        await registry.patch_agent_in_db(agent.agent_id, {"tpm_limit": 7}, client, updated_by="root")
        write_rows(
            'UPDATE "LiteLLM_AgentsTable" SET litellm_params = %s::jsonb WHERE agent_id = %s',
            (params, agent.agent_id),
        )
        write_rows(
            """UPDATE "LiteLLM_ResourceVersion" SET config = jsonb_set(config, '{litellm_params}', %s::jsonb)
               WHERE resource_id = %s AND version = 2""",
            (params, agent.agent_id),
        )
        deployed: Final = read_rows(
            'SELECT id FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s AND version = 2', (agent.agent_id,)
        )[0]["id"]
        assert isinstance(deployed, str)
        hidden: Final = await engine.get(ADMIN, deployed, BASE_URL)
        stale: Final = pending.model_copy(update={"out_of_date": True})
        assert isinstance(hidden, Refusal) and hidden.status_code == 404
        assert await engine.get(ANA, pending.id, BASE_URL) == stale
        assert stale in await engine.list(ANA, "proposed", BASE_URL)
        rename: Final = await _proposed(engine, ANA, edit)
        assert rename.config is not None and rename.config["agent_name"] == "edited"
        assert await engine.get(ANA, rename.id, BASE_URL) == rename
        assert rename in await engine.list(ANA, "proposed", BASE_URL)
        assert read_rows(
            """SELECT config->'litellm_params' = %s::jsonb AS preserved
               FROM "LiteLLM_ResourceVersion" WHERE id = %s""",
            (params, rename.id),
        ) == [{"preserved": True}]
        rejected: Final = await engine.reject(ADMIN, rename.id, "declined", BASE_URL)
        assert isinstance(rejected, Proposal) and rejected.status == "rejected"
        assert rejected == await engine.get(ADMIN, rename.id, BASE_URL)
        deletion: Final = await _proposed(
            engine, ANA, ProposeRequest(resource_type="agent", resource_id=agent.agent_id, change=None)
        )
        assert (deletion.made_from, deletion.out_of_date, deletion.config) == (2, False, None)
        await registry.delete_agent_from_db(agent.agent_id, client, deleted_by="root")


@pytest.mark.asyncio
async def test_proposal_refuses_only_settings_too_deep_to_store(monkeypatch: pytest.MonkeyPatch) -> None:
    name: Final = f"depth-{uuid.uuid4().hex}"
    value: JsonValue = "retained"
    for _ in range(125):
        value = {"setting": value}
    change: Final[dict[str, JsonValue]] = {"agent_name": name, "agent_card_params": CARD_JSON}
    async with _engine(monkeypatch) as (engine, _):
        accepted: Final = await _proposed(
            engine, ANA, ProposeRequest(resource_type="agent", change={**change, "litellm_params": {"metadata": value}})
        )
        deeper: Final[dict[str, JsonValue]] = {**change, "litellm_params": {"metadata": {"setting": value}}}
        refused: Final = await engine.propose(ANA, ProposeRequest(resource_type="agent", change=deeper), BASE_URL)
    assert refused == Refusal(status_code=400, detail="The proposed configuration is nested too deeply")
    assert read_rows(
        """SELECT id, config->'litellm_params'->'metadata' AS value FROM "LiteLLM_ResourceVersion"
           WHERE config->>'agent_name' = %s""",
        (name,),
    ) == [{"id": accepted.id, "value": value}]


@pytest.mark.asyncio
@pytest.mark.parametrize("depth", [126, 199])
async def test_an_edit_cannot_bypass_the_storage_depth_limit_on_a_shallow_agent(
    monkeypatch: pytest.MonkeyPatch, depth: int
) -> None:
    registry: Final = AgentRegistry()
    value: JsonValue = "retained"
    for _ in range(depth):
        value = {"setting": value}
    async with _engine(monkeypatch) as (engine, client):
        agent: Final = await registry.add_agent_to_db(
            {"agent_name": f"shallow-{uuid.uuid4().hex}", "agent_card_params": CARD}, client, created_by="root"
        )
        edit: Final = ProposeRequest(
            resource_type="agent", resource_id=agent.agent_id, change={"litellm_params": {"metadata": value}}
        )
        refused: Final = await engine.propose(ANA, edit, BASE_URL)
        listed: Final = await engine.list(ADMIN, "proposed", BASE_URL)
        await registry.delete_agent_from_db(agent.agent_id, client, deleted_by="root")
    assert refused == Refusal(status_code=400, detail="The proposed configuration is nested too deeply")
    assert (
        read_rows(
            'SELECT id FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s AND status = %s',
            (agent.agent_id, "proposed"),
        )
        == []
    )
    assert all(proposal.resource_id != agent.agent_id for proposal in listed)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caller",
    [
        UserAPIKeyAuth(team_id=TEAM),
        UserAPIKeyAuth(user_id="ana"),
        UserAPIKeyAuth(user_id="cy", team_id=TEAM),
        ANA.model_copy(update={"user_role": LitellmUserRoles.INTERNAL_USER_VIEW_ONLY}),
        ANA.model_copy(update={"user_role": LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY}),
    ],
    ids=("no-user", "no-team", "not-a-member", "view-only-member", "view-only-admin-member"),
)
async def test_only_a_member_of_the_keys_team_may_propose(
    monkeypatch: pytest.MonkeyPatch, caller: UserAPIKeyAuth
) -> None:
    async with _engine(monkeypatch) as (engine, _):
        refusal: Final = await engine.propose(caller, _create(f"cr-denied-{uuid.uuid4().hex}"), BASE_URL)
    assert isinstance(refusal, Refusal)
    assert refusal.status_code == 403


@pytest.mark.asyncio
async def test_an_update_needs_an_agent_the_team_reaches_in_the_database(monkeypatch: pytest.MonkeyPatch) -> None:
    name: Final = f"cr-reach-{uuid.uuid4().hex}"
    restricted: Final = ANA.model_copy(
        update={"object_permission": LiteLLM_ObjectPermissionTable(object_permission_id="p", agents=["other"])}
    )
    async with _engine(monkeypatch) as (engine, client):
        agent: Final = await AgentRegistry().add_agent_to_db(
            {"agent_name": name, "agent_card_params": CARD}, client, created_by="root"
        )
        change: Final = ProposeRequest(resource_type="agent", resource_id=agent.agent_id, change={"agent_name": "x"})
        unreachable: Final = await engine.propose(restricted, change, BASE_URL)
        missing: Final = await engine.propose(
            ANA, change.model_copy(update={"resource_id": str(uuid.uuid4())}), BASE_URL
        )
        await AgentRegistry().delete_agent_from_db(agent.agent_id, client, deleted_by="root")
    assert isinstance(unreachable, Refusal)
    assert isinstance(missing, Refusal)
    assert (unreachable.status_code, missing.status_code) == (403, 404)


@pytest.mark.asyncio
@pytest.mark.parametrize("actions", product(("withdraw", "reject"), repeat=3))
async def test_only_the_first_decision_changes_a_proposal(
    monkeypatch: pytest.MonkeyPatch, actions: tuple[str, ...]
) -> None:
    async with _engine(monkeypatch) as (engine, _):
        proposal: Final = await _proposed(engine, ANA, _create(f"cr-retry-{uuid.uuid4().hex}"))
        results: Final = [
            await engine.withdraw(ANA, proposal.id, BASE_URL)
            if action == "withdraw"
            else await engine.reject(ADMIN, proposal.id, f"reason {index}", BASE_URL)
            for index, action in enumerate(actions)
        ]
        reader: Final = ANA if actions[0] == "withdraw" else ADMIN
        final: Final = await engine.get(reader, proposal.id, BASE_URL)
    assert isinstance(final, Proposal)
    expected: Final = ("withdrawn", "ana", None) if actions[0] == "withdraw" else ("rejected", "root", "reason 0")
    assert (final.status, final.decided_by, final.note) == expected
    assert results[0] == final
    assert results[1:] == [Refusal(status_code=409, detail=f"Change request {proposal.id} is already decided")] * 2


@pytest.mark.asyncio
async def test_concurrent_withdrawal_and_rejection_have_one_durable_winner(monkeypatch: pytest.MonkeyPatch) -> None:
    async with _engine(monkeypatch) as (engine, _):
        proposal: Final = await _proposed(engine, ANA, _create(f"cr-race-{uuid.uuid4().hex}"))
        results: Final = await asyncio.gather(
            engine.withdraw(ANA, proposal.id, BASE_URL),
            engine.reject(ADMIN, proposal.id, "declined", BASE_URL),
        )
        reader: Final = ANA if isinstance(results[0], Proposal) else ADMIN
        final: Final = await engine.get(reader, proposal.id, BASE_URL)
    assert isinstance(final, Proposal)
    assert final.status in ("withdrawn", "rejected")
    assert [result for result in results if isinstance(result, Proposal)] == [final]
    assert [result.status_code for result in results if isinstance(result, Refusal)] == [409]


@pytest.mark.asyncio
async def test_withdraw_is_the_proposers_and_only_while_proposed(monkeypatch: pytest.MonkeyPatch) -> None:
    async with _engine(monkeypatch) as (engine, _):
        proposal: Final = await _proposed(engine, ANA, _create(f"cr-withdraw-{uuid.uuid4().hex}"))
        by_other: Final = await engine.withdraw(BEN, proposal.id, BASE_URL)
        withdrawn: Final = await engine.withdraw(ANA, proposal.id, BASE_URL)
        again: Final = await engine.withdraw(ANA, proposal.id, BASE_URL)
    assert isinstance(by_other, Refusal)
    assert isinstance(withdrawn, Proposal)
    assert isinstance(again, Refusal)
    assert by_other.status_code == 404
    assert (withdrawn.status, withdrawn.decided_by, withdrawn.decided_at is not None) == ("withdrawn", "ana", True)
    assert again.status_code == 409


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role", [LitellmUserRoles.INTERNAL_USER_VIEW_ONLY, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY], ids=("member", "admin")
)
async def test_a_view_only_proposer_cannot_withdraw(monkeypatch: pytest.MonkeyPatch, role: LitellmUserRoles) -> None:
    async with _engine(monkeypatch) as (engine, _):
        proposal: Final = await _proposed(engine, ANA, _create(f"cr-view-only-{uuid.uuid4().hex}"))
        refusal: Final = await engine.withdraw(ANA.model_copy(update={"user_role": role}), proposal.id, BASE_URL)
        after: Final = await engine.get(ANA, proposal.id, BASE_URL)
    assert isinstance(refusal, Refusal)
    assert isinstance(after, Proposal)
    assert (refusal.status_code, after.status) == (403, "proposed")


@pytest.mark.asyncio
async def test_reject_is_a_proxy_admins_who_did_not_propose_it(monkeypatch: pytest.MonkeyPatch) -> None:
    admin_on_team: Final = ADMIN.model_copy(update={"user_id": "ana", "team_id": TEAM})
    async with _engine(monkeypatch) as (engine, _):
        proposal: Final = await _proposed(engine, ANA, _create(f"cr-reject-{uuid.uuid4().hex}"))
        by_member: Final = await engine.reject(BEN, proposal.id, None, BASE_URL)
        by_viewer: Final = await engine.reject(VIEWER, proposal.id, None, BASE_URL)
        by_proposer: Final = await engine.reject(admin_on_team, proposal.id, None, BASE_URL)
        rejected: Final = await engine.reject(ADMIN, proposal.id, "use the shared upstream", BASE_URL)
        again: Final = await engine.reject(ADMIN, proposal.id, None, BASE_URL)
    assert isinstance(by_member, Refusal)
    assert isinstance(by_viewer, Refusal)
    assert isinstance(by_proposer, Refusal)
    assert isinstance(rejected, Proposal)
    assert isinstance(again, Refusal)
    assert (by_member.status_code, by_viewer.status_code, by_proposer.status_code, again.status_code) == (
        403,
        403,
        403,
        409,
    )
    assert (rejected.status, rejected.decided_by, rejected.note) == ("rejected", "root", "use the shared upstream")


@pytest.mark.asyncio
async def test_a_proposal_is_read_by_its_proposer_and_admins_only(monkeypatch: pytest.MonkeyPatch) -> None:
    async with _engine(monkeypatch) as (engine, _):
        first: Final = await _proposed(engine, ANA, _create(f"cr-read-{uuid.uuid4().hex}"))
        second: Final = await _proposed(engine, ANA, _create(f"cr-read-{uuid.uuid4().hex}"))
        reads: Final = {
            caller.user_id: await engine.get(caller, first.id, BASE_URL) for caller in (ANA, BEN, ADMIN, VIEWER)
        }
        listed: Final = {
            caller.user_id: [p.id for p in await engine.list(caller, "proposed", BASE_URL)]
            for caller in (ANA, BEN, VIEWER)
        }
    assert {user: isinstance(read, Proposal) for user, read in reads.items()} == {
        "ana": True,
        "ben": False,
        "root": True,
        "viewer": True,
    }
    proposals: Final = {first.id, second.id}
    assert {user: [pid for pid in ids if pid in proposals] for user, ids in listed.items()} == {
        "ana": [second.id, first.id],
        "ben": [],
        "viewer": [second.id, first.id],
    }


@pytest.mark.asyncio
async def test_a_proposed_secret_is_stored_and_never_returned(monkeypatch: pytest.MonkeyPatch) -> None:
    secret: Final = "-".join(("proposed", "provider", "credential"))
    async with _engine(monkeypatch) as (engine, _):
        proposal: Final = await _proposed(engine, ANA, _create(f"cr-secret-{uuid.uuid4().hex}", api_key=secret))
        as_admin: Final = await engine.get(ADMIN, proposal.id, BASE_URL)
    assert isinstance(as_admin, Proposal)
    assert proposal.config is not None
    assert as_admin.config is not None
    assert proposal.config["litellm_params"] == as_admin.config["litellm_params"]
    assert as_admin.config["litellm_params"] == {"model": "a2a/upstream", "api_key": REDACTED_BY_LITELM_STRING}
    assert _stored_params(proposal)["api_key"] == secret


@pytest.mark.asyncio
async def test_an_update_that_echoes_a_masked_key_stores_the_live_key(monkeypatch: pytest.MonkeyPatch) -> None:
    secret: Final = "-".join(("stored", "provider", "credential"))
    name: Final = f"cr-keep-{uuid.uuid4().hex}"
    async with _engine(monkeypatch) as (engine, client):
        agent: Final = await AgentRegistry().add_agent_to_db(
            {
                "agent_name": name,
                "agent_card_params": CARD,
                "litellm_params": {"model": "a2a/upstream", "api_key": secret},
            },
            client,
            created_by="root",
        )
        proposal: Final = await _proposed(
            engine,
            ANA,
            ProposeRequest(
                resource_type="agent",
                resource_id=agent.agent_id,
                change={
                    "agent_name": f"{name}-v2",
                    "litellm_params": {"model": "a2a/upstream", "api_key": REDACTED_BY_LITELM_STRING},
                },
            ),
        )
        await AgentRegistry().delete_agent_from_db(agent.agent_id, client, deleted_by="root")
    assert _stored_params(proposal) == {"model": "a2a/upstream", "api_key": secret}
    assert proposal.config is not None
    assert proposal.config["litellm_params"] == {"model": "a2a/upstream", "api_key": REDACTED_BY_LITELM_STRING}


@pytest.mark.asyncio
async def test_a_delete_proposal_stores_no_config(monkeypatch: pytest.MonkeyPatch) -> None:
    name: Final = f"cr-delete-{uuid.uuid4().hex}"
    async with _engine(monkeypatch) as (engine, client):
        agent: Final = await AgentRegistry().add_agent_to_db(
            {"agent_name": name, "agent_card_params": CARD}, client, created_by="root"
        )
        proposal: Final = await _proposed(
            engine, ANA, ProposeRequest(resource_type="agent", resource_id=agent.agent_id, change=None)
        )
        await AgentRegistry().delete_agent_from_db(agent.agent_id, client, deleted_by="root")
    stored: Final = read_rows(
        'SELECT config IS NULL AS omitted, made_from FROM "LiteLLM_ResourceVersion" WHERE id = %s', (proposal.id,)
    )
    assert (proposal.config, proposal.made_from, proposal.resource_id) == (None, 1, agent.agent_id)
    assert stored == [{"omitted": True, "made_from": 1}]


@pytest.mark.asyncio
async def test_an_agent_from_config_yaml_is_changed_there(monkeypatch: pytest.MonkeyPatch) -> None:
    registry: Final = AgentRegistry()
    registry.load_agents_from_config([{"agent_name": "configured", "agent_card_params": {"name": "Agent"}}])
    monkeypatch.setattr(agent_resource, "global_agent_registry", registry)
    agent_id: Final = registry.agent_list[0].agent_id
    change: Final = ProposeRequest(resource_type="agent", resource_id=agent_id, change={"agent_name": "renamed"})
    async with _engine(monkeypatch) as (engine, _):
        refusal: Final = await engine.propose(ANA, change, BASE_URL)
    assert refusal == Refusal(status_code=400, detail=f"Agent {agent_id} is defined in config.yaml; change it there")


@pytest.mark.asyncio
async def test_a_proposal_reads_out_of_date_once_the_agent_moves_past_it(monkeypatch: pytest.MonkeyPatch) -> None:
    name: Final = f"cr-stale-{uuid.uuid4().hex}"
    async with _engine(monkeypatch) as (engine, client):
        agent: Final = await AgentRegistry().add_agent_to_db(
            {"agent_name": name, "agent_card_params": CARD}, client, created_by="root"
        )
        proposal: Final = await _proposed(
            engine,
            ANA,
            ProposeRequest(resource_type="agent", resource_id=agent.agent_id, change={"agent_name": f"{name}-v2"}),
        )
        assert await engine.get(ANA, proposal.id, BASE_URL) == proposal
        await AgentRegistry().patch_agent_in_db(agent.agent_id, {"tpm_limit": 7}, client, updated_by="root")
        after_patch: Final = await engine.get(ANA, proposal.id, BASE_URL)
        await AgentRegistry().delete_agent_from_db(agent.agent_id, client, deleted_by="root")
        after_delete: Final = await engine.get(ANA, proposal.id, BASE_URL)
        withdrawn: Final = await engine.withdraw(ANA, proposal.id, BASE_URL)
        assert isinstance(withdrawn, Proposal) and withdrawn.status == "withdrawn" and not withdrawn.out_of_date
        assert await engine.get(ANA, proposal.id, BASE_URL) == withdrawn
        assert await engine.reject(ADMIN, proposal.id, "too late", BASE_URL) == Refusal(
            status_code=409, detail=f"Change request {proposal.id} is already decided"
        )
    assert (proposal.made_from, proposal.out_of_date) == (1, False)
    assert isinstance(after_patch, Proposal)
    assert after_patch.out_of_date
    assert isinstance(after_delete, Proposal)
    assert (after_delete.is_create, after_delete.out_of_date) == (False, True)
