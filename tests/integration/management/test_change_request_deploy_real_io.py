import asyncio
import json
import os
import uuid
from typing import Final

import psycopg
import pytest
from psycopg import sql

import litellm
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry, global_agent_registry
from litellm.proxy.change_requests import agent_resource
from litellm.proxy.change_requests.types import Proposal, ProposeRequest, Refusal, SnapshotConfig, ToDeploy
from litellm.proxy.change_requests.versions import DeployFailed
from litellm.repositories.table_repositories import TeamRepository
from tests.integration._support.database import read_rows, write_rows
from tests.integration.management._change_request_world import (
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


def _reviewed_config(proposal: Proposal) -> SnapshotConfig:
    config: Final = read_rows('SELECT config FROM "LiteLLM_ResourceVersion" WHERE id = %s', (proposal.id,))[0]["config"]
    assert isinstance(config, dict)
    return config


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
    assert versions == [[(1, "deployed", None, "ana", "root", True)]] * 3
    assert [rows[0]["version"] for rows in written] == [1, 1, 1]
    assert all(agent is not None for agent in registered)


@pytest.mark.asyncio
@pytest.mark.parametrize("note", ["test\x00note", "test\ud800note"])
async def test_an_invalid_deploy_note_leaves_the_create_open_for_retry(
    monkeypatch: pytest.MonkeyPatch, note: str
) -> None:
    async with isolated_world(monkeypatch) as world:
        proposal: Final = await world.propose_create(await world.team())
        refused: Final = await world.engine.deploy(ADMIN, proposal.id, BASE_URL, note=note)
        assert isinstance(refused, Refusal) and refused.status_code == 400
        assert agent_rows(proposal.resource_id) == []
        assert versions_of(proposal.resource_id) == [(None, "proposed", None, "ana", None, True)]
        deployed: Final = await world.engine.deploy(ADMIN, proposal.id, BASE_URL, note="approved")
        assert isinstance(deployed, Proposal)
        assert (deployed.status, deployed.version, deployed.note) == ("deployed", 1, "approved")


@pytest.mark.asyncio
async def test_a_create_cannot_reuse_an_id_with_deep_deployed_history(monkeypatch: pytest.MonkeyPatch) -> None:
    async with isolated_world(monkeypatch) as world:
        proposal: Final = await world.propose_create(await world.team())
        params: Final = '{"metadata":' + '{"setting":' * 126 + '"retained"' + "}" * 127
        write_rows(
            """INSERT INTO "LiteLLM_ResourceVersion"
               (id, resource_type, resource_id, made_from, version, status, created_by, decided_by, decided_at, config)
               VALUES (%s, 'agent', %s, 0, 1, 'deployed', 'root', 'root', now(), jsonb_build_object('litellm_params', %s::jsonb))""",
            (str(uuid.uuid4()), proposal.resource_id, params),
        )
        result: Final = await world.deploy(proposal)
        assert isinstance(result, Refusal) and result.status_code == 409
        assert agent_rows(proposal.resource_id) == []
        assert versions_of(proposal.resource_id) == [
            (1, "deployed", 0, "root", "root", True),
            (None, "proposed", None, "ana", None, True),
        ]


@pytest.mark.asyncio
async def test_an_edit_of_a_legacy_agent_cannot_recreate_it_after_an_old_worker_deletes_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent()
        write_rows('DELETE FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s', (agent_id,))
        write_rows('UPDATE "LiteLLM_AgentsTable" SET version = 0 WHERE agent_id = %s', (agent_id,))
        proposal: Final = await world.propose_rename(agent_id, f"legacy-{uuid.uuid4().hex}")
        assert proposal.made_from == 0
        write_rows('DELETE FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', (agent_id,))
        result: Final = await world.deploy(proposal)
        assert isinstance(result, Refusal) and result.status_code == 409
        assert agent_rows(agent_id) == []
        assert versions_of(agent_id) == [(None, "proposed", 0, "ana", None, True)]


@pytest.mark.asyncio
@pytest.mark.parametrize("create", [True, False])
async def test_deploy_keeps_the_deepest_accepted_setting(monkeypatch: pytest.MonkeyPatch, create: bool) -> None:
    params: Final = '{"metadata":' + '{"setting":' * 125 + '"retained"' + "}" * 126
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = None if create else await world.admin_agent()
        name: Final = f"agent-depth-{uuid.uuid4().hex}"
        change: Final = {"agent_name": name, "agent_card_params": dict(CARD)} if create else {}
        proposal: Final = await world.propose(
            ProposeRequest(
                resource_type="agent",
                resource_id=agent_id,
                change={**change, "litellm_params": json.loads(params)},
            ),
            await world.team(),
        )
        deployed: Final = await world.deployed(proposal)
        live: Final = read_rows(
            'SELECT litellm_params = %s::jsonb AS kept FROM "LiteLLM_AgentsTable" WHERE agent_id = %s',
            (params, proposal.resource_id),
        )
        assert live == [{"kept": True}]
        assert _reviewed_config(deployed)["litellm_params"] == json.loads(params)


@pytest.mark.asyncio
@pytest.mark.parametrize("already_rejected", [False, True])
async def test_deploying_a_rename_preserves_a_deep_snapshot_atomically(
    monkeypatch: pytest.MonkeyPatch, already_rejected: bool
) -> None:
    name: Final = f"renamed-{uuid.uuid4().hex}"
    params: Final = '{"metadata":' + '{"setting":' * 126 + '"retained"' + "}" * 127
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent()
        proposal: Final = await world.propose_rename(agent_id, name)
        assert proposal.config is not None
        write_rows(
            'UPDATE "LiteLLM_AgentsTable" SET litellm_params = %s::jsonb WHERE agent_id = %s',
            (params, agent_id),
        )
        write_rows(
            """UPDATE "LiteLLM_ResourceVersion"
               SET config = jsonb_set(config, '{litellm_params}', %s::jsonb) WHERE id = %s""",
            (params, proposal.id),
        )
        if already_rejected:
            assert isinstance(await world.engine.reject(ADMIN, proposal.id, "denied", BASE_URL), Proposal)
        change: Final = ToDeploy(
            proposal.id,
            agent_id,
            _reviewed_config(proposal),
            proposal.team_id,
            False,
            "",
            proposal.created_at,
        )
        resource: Final = agent_resource.AgentResource(world.client)
        if already_rejected:
            with pytest.raises(DeployFailed) as refused:
                await resource.deploy("root", change)
            assert refused.value.status_code == 409
        else:
            written: Final = await resource.deploy("root", change)
            assert written is not None and not isinstance(written, Refusal)
            assert written["litellm_params"] == json.loads(params)
        live: Final = read_rows(
            'SELECT version, agent_name = %s AS renamed FROM "LiteLLM_AgentsTable" WHERE agent_id = %s',
            (name, agent_id),
        )
        history: Final = read_rows(
            "SELECT status, version, note, config->'litellm_params' = %s::jsonb AS preserved "
            'FROM "LiteLLM_ResourceVersion" WHERE id = %s',
            (params, proposal.id),
        )
    if already_rejected:
        assert live == [{"version": 1, "renamed": False}]
        assert history[0]["status"] == "rejected" and history[0]["note"] == "denied"
    else:
        assert live == [{"version": 2, "renamed": True}]
        assert history == [{"status": "deployed", "version": 2, "note": "", "preserved": True}]


@pytest.mark.asyncio
async def test_a_deploy_replaces_a_nested_integer_with_a_json_boolean(monkeypatch: pytest.MonkeyPatch) -> None:
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent({"litellm_params": {"model": "a2a/test", "extra_body": {"flag": 1}}})
        proposal: Final = await world.propose(
            ProposeRequest(
                resource_type="agent",
                resource_id=agent_id,
                change={"litellm_params": {"model": "a2a/test", "extra_body": {"flag": True}}},
            )
        )
        deployed: Final = await world.deployed(proposal)
        assert deployed.version == 2
        rows: Final = read_rows(
            """SELECT config #> '{litellm_params,extra_body,flag}' AS flag FROM "LiteLLM_ResourceVersion"
            WHERE resource_id = %s ORDER BY version""",
            (agent_id,),
        )
        assert type(rows[0]["flag"]) is int
        assert rows[1]["flag"] is True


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
    assert created_versions == [(None, "proposed", None, "ana", None, True)]
    assert renamed_rows == before
    assert [version[:2] for version in renamed_versions] == [(1, "deployed"), (None, "proposed")]


@pytest.mark.asyncio
async def test_a_create_with_a_registered_name_returns_the_admin_create_error_and_can_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name: Final = f"registered-{uuid.uuid4().hex}"
    async with isolated_world(monkeypatch) as world:
        team: Final = await world.team()
        pending: Final = await world.propose_create(team, name)
        holder: Final = await world.deployed(await world.propose_create(team, name))
        assert await world.deploy(pending) == Refusal(status_code=400, detail=f"Agent with name {name} already exists")
        assert agent_rows(pending.resource_id) == []
        assert versions_of(pending.resource_id) == [(None, "proposed", None, "ana", None, True)]
        await world.deployed(await world.propose_rename(holder.resource_id, f"{name}-moved"))
        assert (await world.deployed(pending)).version == 1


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
    assert versions == [(1, "deployed", None, "root", "root", True), (None, "proposed", 1, "ana", None, True)]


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
    assert versions == [(None, "proposed", None, "ana", None, True)]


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
    assert versions == [(None, "proposed", None, "ana", None, True)]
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
        (1, "deployed", None, "root", "root", True),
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


@pytest.mark.asyncio
async def test_a_different_snapshot_cannot_land_under_the_reviewed_id(monkeypatch: pytest.MonkeyPatch) -> None:
    async with isolated_world(monkeypatch) as world:
        team: Final = await world.team(agents=["existing-agent"])
        proposal: Final = await world.propose_create(team)
        assert proposal.config is not None
        reviewed: Final = _reviewed_config(proposal)
        changed: Final = ToDeploy(
            proposal.id,
            proposal.resource_id,
            {**reviewed, "agent_name": f"other-{uuid.uuid4().hex}"},
            team,
            True,
            None,
            proposal.created_at,
        )
        with pytest.raises(DeployFailed) as failure:
            await agent_resource.AgentResource(world.client).deploy("root", changed)
        assert failure.value.status_code == 409
        assert agent_rows(proposal.resource_id) == []
        assert team_agents(team) == ["existing-agent"]
        assert _reviewed_config(proposal) == reviewed
        await world.deployed(proposal)
        assert _reviewed_config(proposal) == reviewed


@pytest.mark.asyncio
async def test_the_first_legacy_deployment_keeps_the_original_and_the_reviewed_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent()
        write_rows('DELETE FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s', (agent_id,))
        write_rows('UPDATE "LiteLLM_AgentsTable" SET version = 0 WHERE agent_id = %s', (agent_id,))
        proposal: Final = await world.propose_rename(agent_id, f"legacy-{uuid.uuid4().hex}")
        deployed: Final = await world.deployed(proposal)
        assert (deployed.id, deployed.version) == (proposal.id, 1)
        assert versions_of(agent_id) == [
            (0, "deployed", 0, "root", "root", True),
            (1, "deployed", 0, "ana", "root", True),
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("create", [True, False])
async def test_deploy_rechecks_destination_policy_after_proposal(monkeypatch: pytest.MonkeyPatch, create: bool) -> None:
    async with isolated_world(monkeypatch) as world:
        team: Final = await world.team()
        agent_id: Final = None if create else await world.admin_agent()
        monkeypatch.setattr(litellm, "user_url_allowed_hosts", ["10.0.0.5:8000"])
        proposal: Final = await world.propose(
            ProposeRequest(
                resource_type="agent",
                resource_id=agent_id,
                change={
                    "agent_name": f"cr-deploy-{uuid.uuid4().hex}",
                    "agent_card_params": {**CARD, "url": "http://10.0.0.5:8000/a2a"},
                },
            ),
            team,
        )
        target: Final = proposal.resource_id
        before: Final = (agent_rows(target), versions_of(target))
        monkeypatch.setattr(litellm, "user_url_allowed_hosts", [])
        refused: Final = await world.deploy(proposal)
        assert isinstance(refused, Refusal) and refused.status_code == 400
        assert (agent_rows(target), versions_of(target)) == before
        monkeypatch.setattr(litellm, "user_url_allowed_hosts", ["10.0.0.5:8000"])
        await world.deployed(proposal)


@pytest.mark.asyncio
async def test_a_recreated_team_cannot_receive_an_old_proposals_grant(monkeypatch: pytest.MonkeyPatch) -> None:
    async with isolated_world(monkeypatch) as world:
        team: Final = await world.team()
        proposal: Final = await world.propose_create(team)
        remove_team(team)
        await TeamRepository(world.client, use_writer=True).table.create(
            data={"team_id": team, "access_group_ids": ["another-group"]}
        )
        result: Final = await world.deploy(proposal)
        assert isinstance(result, Refusal) and result.status_code == 400
        assert team_agents(team) is None
        assert agent_rows(proposal.resource_id) == []
        assert versions_of(proposal.resource_id) == [(None, "proposed", None, "ana", None, True)]
