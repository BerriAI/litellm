import asyncio
import os
import uuid
from typing import Final

import psycopg
import pytest
from integration._support.database import read_rows
from integration.management._change_request_world import (
    ADMIN,
    BASE_URL,
    CARD,
    KILL_SWITCH,
    VIEWER,
    agent_rows,
    isolated_world,
    remove_team,
    team_agents,
    versions_of,
)
from psycopg import sql

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry, global_agent_registry
from litellm.proxy.change_requests import agent_resource
from litellm.proxy.change_requests.types import Proposal, ProposeRequest, Refusal


@pytest.mark.asyncio
async def test_a_deployed_create_is_version_1_and_joins_only_the_grants_of_a_team_that_restricts_agents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with isolated_world(monkeypatch) as world:
        restricted: Final = await world.team(agents=["existing-agent"])
        unrestricted: Final = await world.team()
        by_access_group: Final = await world.team(access_group="group-a")
        proposals: Final = [await world.propose_create(team) for team in (restricted, unrestricted, by_access_group)]
        deployed: Final = [await world.deployed(proposal) for proposal in proposals]
        grants: Final = [team_agents(team) for team in (restricted, unrestricted, by_access_group)]
        versions: Final = [versions_of(proposal.resource_id) for proposal in proposals]
        written: Final = [agent_rows(proposal.resource_id) for proposal in proposals]
        registered: Final = [global_agent_registry.get_agent_by_id(proposal.resource_id) for proposal in proposals]
    assert [(proposal.status, proposal.version, proposal.decided_by) for proposal in deployed] == [
        ("deployed", 1, "root")
    ] * 3
    assert grants == [["existing-agent", proposals[0].resource_id], None, [proposals[2].resource_id]]
    assert versions == [[(1, "deployed", 0, "ana", "root", True)]] * 3
    assert [rows[0]["version"] for rows in written] == [1, 1, 1]
    assert all(agent is not None for agent in registered)


@pytest.mark.asyncio
async def test_a_deploy_lands_only_while_the_agent_is_at_the_version_its_proposal_was_made_from(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_name: Final = f"first-{uuid.uuid4().hex}"
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent()
        first: Final = await world.propose_rename(agent_id, first_name)
        second: Final = await world.propose_rename(agent_id, f"second-{uuid.uuid4().hex}")
        landed: Final = await world.deploy(first)
        refused: Final = await world.deploy(second)
        second_now: Final = await world.engine.get(ADMIN, second.id, BASE_URL)
        written: Final = agent_rows(agent_id)
        versions: Final = versions_of(agent_id)
    assert isinstance(landed, Proposal)
    assert (landed.status, landed.version) == ("deployed", 2)
    assert isinstance(refused, Refusal)
    assert refused.status_code == 409
    assert isinstance(second_now, Proposal)
    assert (second_now.status, second_now.version, second_now.out_of_date) == ("proposed", None, True)
    assert (written[0]["agent_name"], written[0]["version"]) == (first_name, 2)
    assert [version[:2] for version in versions] == [(1, "deployed"), (2, "deployed"), (None, "proposed")]


@pytest.mark.asyncio
async def test_a_deploy_after_an_admin_patch_or_delete_is_refused_and_writes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with isolated_world(monkeypatch) as world:
        patched_id: Final = await world.admin_agent()
        deleted_id: Final = await world.admin_agent()
        after_patch: Final = await world.propose_rename(patched_id, f"patched-{uuid.uuid4().hex}")
        after_delete: Final = await world.propose_rename(deleted_id, f"deleted-{uuid.uuid4().hex}")
        before: Final = agent_rows(patched_id)
        await AgentRegistry().patch_agent_in_db(patched_id, {"tpm_limit": 7}, world.client, updated_by="other-admin")
        await AgentRegistry().delete_agent_from_db(deleted_id, world.client, deleted_by="other-admin")
        patched_result: Final = await world.deploy(after_patch)
        deleted_result: Final = await world.deploy(after_delete)
        patched_rows: Final = agent_rows(patched_id)
        patched_versions: Final = versions_of(patched_id)
        deleted_rows: Final = agent_rows(deleted_id)
        deleted_versions: Final = versions_of(deleted_id)
    assert isinstance(patched_result, Refusal)
    assert isinstance(deleted_result, Refusal)
    assert (patched_result.status_code, deleted_result.status_code) == (409, 409)
    assert patched_rows == [{**before[0], "tpm_limit": 7, "version": 2}]
    assert [version[:2] for version in patched_versions] == [(1, "deployed"), (2, "deployed"), (None, "proposed")]
    assert deleted_rows == []
    assert [version[:2] for version in deleted_versions] == [(1, "deployed"), (2, "deployed"), (None, "proposed")]
    assert deleted_versions[1][5] is False


@pytest.mark.asyncio
async def test_two_deploys_of_one_proposal_at_once_land_it_once(monkeypatch: pytest.MonkeyPatch) -> None:
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent()
        proposal: Final = await world.propose_rename(agent_id, f"once-{uuid.uuid4().hex}")
        results: Final = await asyncio.gather(world.deploy(proposal), world.deploy(proposal))
        written: Final = agent_rows(agent_id)
        versions: Final = versions_of(agent_id)
    assert sorted(type(result).__name__ for result in results) == ["Proposal", "Refusal"]
    assert [result.status_code for result in results if isinstance(result, Refusal)] == [409]
    assert written[0]["version"] == 2
    assert [version[:2] for version in versions] == [(1, "deployed"), (2, "deployed")]


@pytest.mark.asyncio
async def test_a_name_taken_after_proposing_refuses_the_deploy_with_the_registration_conflict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_name: Final = f"created-{uuid.uuid4().hex}"
    renamed_name: Final = f"renamed-{uuid.uuid4().hex}"
    async with isolated_world(monkeypatch) as world:
        create: Final = await world.propose_create(await world.team(), created_name)
        agent_id: Final = await world.admin_agent()
        rename: Final = await world.propose_rename(agent_id, renamed_name)
        before: Final = agent_rows(agent_id)
        await world.admin_agent({"agent_name": created_name})
        await world.admin_agent({"agent_name": renamed_name})
        created_result: Final = await world.deploy(create)
        renamed_result: Final = await world.deploy(rename)
        created_rows: Final = agent_rows(create.resource_id)
        created_versions: Final = versions_of(create.resource_id)
        renamed_rows: Final = agent_rows(agent_id)
        renamed_versions: Final = versions_of(agent_id)
    assert isinstance(created_result, Refusal)
    assert isinstance(renamed_result, Refusal)
    assert (created_result.status_code, renamed_result.status_code) == (409, 409)
    assert "already registered" in created_result.detail
    assert created_rows == []
    assert created_versions == [(None, "proposed", 0, "ana", None, True)]
    assert renamed_rows == before
    assert [version[:2] for version in renamed_versions] == [(1, "deployed"), (None, "proposed")]


@pytest.mark.asyncio
async def test_a_rename_to_a_name_taken_by_config_leaves_the_proposal_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry: Final = AgentRegistry()
    monkeypatch.setattr(agent_resource, "global_agent_registry", registry)
    name: Final = f"config-{uuid.uuid4().hex}"
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent()
        rename: Final = await world.propose_rename(agent_id, name)
        before: Final = agent_rows(agent_id)
        registry.load_agents_from_config([{"agent_name": name, "agent_card_params": CARD}])
        result: Final = await world.deploy(rename)
        written: Final = agent_rows(agent_id)
        versions: Final = versions_of(agent_id)
    assert result == Refusal(status_code=400, detail=f"Agent with name {name} already exists")
    assert written == before
    assert versions == [(1, "deployed", 0, "root", "root", True), (None, "proposed", 1, "ana", None, True)]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_create", (False, True))
async def test_a_deploy_reuses_a_name_released_in_the_database_even_if_the_registry_still_lists_it(
    monkeypatch: pytest.MonkeyPatch,
    is_create: bool,
) -> None:
    name: Final = f"reused-{uuid.uuid4().hex}"
    async with isolated_world(monkeypatch) as world:
        team_id: Final = await world.team()
        holder: Final = await world.deployed(await world.propose_create(team_id, name))
        proposal: Final = (
            await world.propose_create(team_id, name)
            if is_create
            else await world.propose_rename(await world.admin_agent(), name)
        )
        await AgentRegistry().patch_agent_in_db(
            holder.resource_id, {"agent_name": f"{name}-moved"}, world.client, "root"
        )
        stale_ids: Final = tuple(agent.agent_id for agent in global_agent_registry.get_agent_list([name]))
        landed: Final = await world.deployed(proposal)
        listed_ids: Final = tuple(agent.agent_id for agent in global_agent_registry.get_agent_list([name]))
    assert stale_ids == (holder.resource_id,)
    assert (landed.status, landed.version) == ("deployed", 1 if is_create else 2)
    assert listed_ids == (proposal.resource_id,)


@pytest.mark.asyncio
@pytest.mark.parametrize("delete", (False, True))
@pytest.mark.parametrize("reuse", (False, True))
async def test_a_deploy_after_a_peer_rename_forgets_the_old_id_binding_but_keeps_a_new_owner_of_the_name(
    monkeypatch: pytest.MonkeyPatch, delete: bool, reuse: bool
) -> None:
    old: Final = f"old-{uuid.uuid4().hex}"
    new: Final = f"new-{uuid.uuid4().hex}"
    async with isolated_world(monkeypatch) as world:
        team: Final = await world.team()
        original: Final = await world.deployed(await world.propose_create(team, old))
        agent_id: Final = original.resource_id
        await AgentRegistry().patch_agent_in_db(agent_id, {"agent_name": f"{old}-moved"}, world.client, "root")
        owner: Final = await world.deployed(await world.propose_create(team, old)) if reuse else None
        change: Final = None if delete else {"agent_name": new}
        proposal: Final = await world.propose(
            ProposeRequest(resource_type="agent", resource_id=agent_id, change=change)
        )
        await world.deployed(proposal)
        listed: Final = sorted((a.agent_name, a.agent_id) for a in global_agent_registry.get_agent_list())
        names: Final = global_agent_registry.db_agent_names
        by_id: Final = global_agent_registry.get_agent_by_id(agent_id)
        by_name: Final = global_agent_registry.get_agent_by_name(new)
        previous: Final = global_agent_registry.get_agent_by_name(old)
    expected: Final = ([] if owner is None else [(old, owner.resource_id)]) + ([] if delete else [(new, agent_id)])
    assert listed == sorted(expected)
    assert names == {name for name, _ in expected}
    assert by_id == by_name
    assert (None if by_id is None else by_id.agent_name) == (None if delete else new)
    assert (None if previous is None else previous.agent_id) == (None if owner is None else owner.resource_id)


@pytest.mark.asyncio
async def test_a_deploy_of_a_create_whose_team_was_deleted_is_a_400_and_writes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with isolated_world(monkeypatch) as world:
        team_id: Final = await world.team(agents=["existing-agent"])
        proposal: Final = await world.propose_create(team_id)
        remove_team(team_id)
        result: Final = await world.deploy(proposal)
        written: Final = agent_rows(proposal.resource_id)
        versions: Final = versions_of(proposal.resource_id)
    assert isinstance(result, Refusal)
    assert result.status_code == 400
    assert written == []
    assert versions == [(None, "proposed", 0, "ana", None, True)]


@pytest.mark.asyncio
async def test_a_grant_that_fails_rolls_the_whole_deploy_back(monkeypatch: pytest.MonkeyPatch) -> None:
    blocker: Final = f"cr_block_grant_{uuid.uuid4().hex}"
    async with isolated_world(monkeypatch) as world:
        team_id: Final = await world.team(agents=["existing-agent"])
        proposal: Final = await world.propose_create(team_id)
        permission_id: Final = read_rows(
            'SELECT object_permission_id FROM "LiteLLM_TeamTable" WHERE team_id = %s', (team_id,)
        )[0]["object_permission_id"]
        with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as connection:
            connection.execute(
                sql.SQL(
                    "CREATE FUNCTION {name}() RETURNS trigger AS $$ BEGIN RAISE EXCEPTION 'grant blocked'; END $$ "
                    "LANGUAGE plpgsql"
                ).format(name=sql.Identifier(blocker))
            )
            connection.execute(
                sql.SQL(
                    'CREATE TRIGGER {name} BEFORE UPDATE ON "LiteLLM_ObjectPermissionTable" FOR EACH ROW '
                    "WHEN (NEW.object_permission_id = {permission}) EXECUTE PROCEDURE {name}()"
                ).format(name=sql.Identifier(blocker), permission=sql.Literal(permission_id))
            )
            try:
                with pytest.raises(Exception, match="grant blocked"):
                    await world.deploy(proposal)
            finally:
                connection.execute(
                    sql.SQL('DROP TRIGGER {name} ON "LiteLLM_ObjectPermissionTable"').format(
                        name=sql.Identifier(blocker)
                    )
                )
                connection.execute(sql.SQL("DROP FUNCTION {name}()").format(name=sql.Identifier(blocker)))
        written: Final = agent_rows(proposal.resource_id)
        versions: Final = versions_of(proposal.resource_id)
        grants: Final = team_agents(team_id)
        assert global_agent_registry.get_agent_by_id(proposal.resource_id) is None
        retried: Final = await world.deployed(proposal)
        after_retry: Final = team_agents(team_id)
    assert written == []
    assert versions == [(None, "proposed", 0, "ana", None, True)]
    assert grants == ["existing-agent"]
    assert (retried.id, retried.version) == (proposal.id, 1)
    assert after_retry == ["existing-agent", proposal.resource_id]


@pytest.mark.asyncio
async def test_a_deployed_update_leaves_what_only_an_admin_sets_and_a_deployed_delete_removes_the_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent(
            {"kill_switch": KILL_SWITCH, "tpm_limit": 11, "access_group_ids": ["group-a"]}
        )
        before: Final = agent_rows(agent_id)
        renamed: Final = f"renamed-{uuid.uuid4().hex}"
        await world.deployed(await world.propose_rename(agent_id, renamed))
        after_update: Final = agent_rows(agent_id)
        registered: Final = global_agent_registry.get_agent_by_name(renamed)
        delete: Final = await world.propose(ProposeRequest(resource_type="agent", resource_id=agent_id, change=None))
        deleted: Final = await world.deployed(delete)
        after_delete: Final = agent_rows(agent_id)
        versions: Final = versions_of(agent_id)
        still_registered: Final = global_agent_registry.get_agent_by_name(renamed)
    assert after_update == [{**before[0], "agent_name": renamed, "version": 2}]
    assert registered is not None
    assert (deleted.status, deleted.version, deleted.config) == ("deployed", 3, None)
    assert after_delete == []
    assert still_registered is None
    assert versions == [
        (1, "deployed", 0, "root", "root", True),
        (2, "deployed", 1, "ana", "root", True),
        (3, "deployed", 2, "ana", "root", False),
    ]


@pytest.mark.asyncio
async def test_only_a_proxy_admin_who_did_not_propose_it_deploys_and_only_once(monkeypatch: pytest.MonkeyPatch) -> None:
    async with isolated_world(monkeypatch) as world:
        proposal: Final = await world.propose_create(await world.team())
        proposer_admin: Final = ADMIN.model_copy(update={"user_id": "ana"})
        refused: Final = [
            await world.deploy(proposal, caller)
            for caller in (UserAPIKeyAuth(user_id="ben", team_id="team-a"), VIEWER, proposer_admin)
        ]
        written_before: Final = agent_rows(proposal.resource_id)
        await world.deployed(proposal)
        again: Final = await world.deploy(proposal)
    assert [(refusal.status_code if isinstance(refusal, Refusal) else None) for refusal in refused] == [403, 403, 403]
    assert written_before == []
    assert isinstance(again, Refusal)
    assert again.status_code == 409
