import asyncio
import os
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from itertools import product
from typing import Final

import pytest
from integration._support.database import read_rows

from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.proxy import proxy_server
from litellm.proxy._types import (
    LiteLLM_ObjectPermissionTable,
    LiteLLM_TeamTable,
    LitellmUserRoles,
    Member,
    UserAPIKeyAuth,
)
from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry, global_agent_registry
from litellm.proxy.change_requests.agent_resource import AgentResource
from litellm.proxy.change_requests.engine import ChangeRequests
from litellm.proxy.change_requests.types import Proposal, ProposeRequest, Refusal
from litellm.proxy.utils import PrismaClient
from litellm.types.agents import AgentResponse
from tests.integration._support.prisma_clients import connected_proxy_prisma

BASE_URL: Final = "http://gateway.example/"
TEAM: Final = "team-a"
CARD: Final = {"name": "Agent", "url": "https://93.184.215.14/a2a", "protocolVersion": "1.0"}
ANA: Final = UserAPIKeyAuth(user_id="ana", team_id=TEAM)
BEN: Final = UserAPIKeyAuth(user_id="ben", team_id=TEAM)
ADMIN: Final = UserAPIKeyAuth(user_id="root", user_role=LitellmUserRoles.PROXY_ADMIN)
VIEWER: Final = UserAPIKeyAuth(user_id="viewer", user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY)


async def _team(team_id: str) -> LiteLLM_TeamTable | None:
    return LiteLLM_TeamTable(
        team_id=team_id, members_with_roles=[Member(user_id="ana", role="user"), Member(user_id="ben", role="user")]
    )


@asynccontextmanager
async def _engine(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[tuple[ChangeRequests, PrismaClient]]:
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        yield ChangeRequests(client, {"agent": AgentResource(client)}, _team), client


def _create(name: str, *, api_key: str | None = None) -> ProposeRequest:
    return ProposeRequest(
        resource_type="agent",
        change={
            "agent_name": name,
            "agent_card_params": CARD,
            "litellm_params": {"model": "a2a/upstream", **({} if api_key is None else {"api_key": api_key})},
        },
    )


async def _proposed(engine: ChangeRequests, caller: UserAPIKeyAuth, request: ProposeRequest) -> Proposal:
    proposal: Final = await engine.propose(caller, request, BASE_URL)
    assert isinstance(proposal, Proposal), proposal
    return proposal


@pytest.mark.asyncio
async def test_a_team_member_proposes_a_create(monkeypatch: pytest.MonkeyPatch) -> None:
    name: Final = f"cr-create-{uuid.uuid4().hex}"
    async with _engine(monkeypatch) as (engine, _):
        proposal: Final = await _proposed(engine, ANA, _create(name))
    assert (proposal.status, proposal.made_from, proposal.version, proposal.out_of_date) == ("proposed", 0, None, False)
    assert (proposal.team_id, proposal.created_by, proposal.decided_by) == (TEAM, "ana", None)
    assert proposal.config is not None
    assert proposal.config["agent_name"] == name
    assert uuid.UUID(proposal.resource_id)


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
    assert listed["ana"][:2] == [second.id, first.id]
    assert first.id not in listed["ben"]
    assert listed["viewer"].index(second.id) < listed["viewer"].index(first.id)


@pytest.mark.asyncio
async def test_a_proposed_secret_is_stored_and_never_returned(monkeypatch: pytest.MonkeyPatch) -> None:
    secret: Final = "-".join(("proposed", "provider", "credential"))
    async with _engine(monkeypatch) as (engine, _):
        proposal: Final = await _proposed(engine, ANA, _create(f"cr-secret-{uuid.uuid4().hex}", api_key=secret))
        as_admin: Final = await engine.get(ADMIN, proposal.id, BASE_URL)
    stored: Final = read_rows('SELECT config FROM "LiteLLM_ResourceVersion" WHERE id = %s', (proposal.id,))
    assert isinstance(as_admin, Proposal)
    assert proposal.config is not None
    assert as_admin.config is not None
    assert proposal.config["litellm_params"] == as_admin.config["litellm_params"]
    assert as_admin.config["litellm_params"] == {"model": "a2a/upstream", "api_key": REDACTED_BY_LITELM_STRING}
    assert stored[0]["config"]["litellm_params"]["api_key"] == secret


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
    stored: Final = read_rows('SELECT config FROM "LiteLLM_ResourceVersion" WHERE id = %s', (proposal.id,))
    assert stored[0]["config"]["litellm_params"] == {"model": "a2a/upstream", "api_key": secret}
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
    stored: Final = read_rows('SELECT config, made_from FROM "LiteLLM_ResourceVersion" WHERE id = %s', (proposal.id,))
    assert (proposal.config, proposal.made_from, proposal.resource_id) == (None, 1, agent.agent_id)
    assert stored == [{"config": None, "made_from": 1}]


@pytest.mark.asyncio
async def test_an_agent_from_config_yaml_is_changed_there(monkeypatch: pytest.MonkeyPatch) -> None:
    agent_id: Final = f"config-{uuid.uuid4().hex}"
    monkeypatch.setattr(
        global_agent_registry,
        "agent_list",
        [AgentResponse(agent_id=agent_id, agent_name=agent_id, agent_card_params=CARD)],
    )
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
        await AgentRegistry().patch_agent_in_db(agent.agent_id, {"tpm_limit": 7}, client, updated_by="root")
        after_patch: Final = await engine.get(ANA, proposal.id, BASE_URL)
        await AgentRegistry().delete_agent_from_db(agent.agent_id, client, deleted_by="root")
    assert (proposal.made_from, proposal.out_of_date) == (1, False)
    assert isinstance(after_patch, Proposal)
    assert after_patch.out_of_date
