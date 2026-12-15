import asyncio
import os
import uuid
from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack, ExitStack
from typing import Final

import psycopg
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from psycopg.types.json import Jsonb

from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
from litellm.proxy.change_requests import agent_resource
from litellm.proxy.change_requests.agent_resource import AgentResource
from litellm.proxy.change_requests.engine import ChangeRequests
from litellm.proxy.change_requests.types import Proposal, Refusal, RollbackRequest, SnapshotConfig
from litellm.proxy.management_endpoints.access_group_endpoints import (
    create_access_group,
    delete_access_group,
)
from litellm.types.access_group import AccessGroupCreateRequest
from litellm.types.agents import PatchAgentRequest
from litellm.types.proxy.agent_identity import EntraIdentityConfig
from tests.integration._support.client import eventually
from tests.integration._support.database import read_rows, write_rows
from tests.integration.management._change_request_routed_world import new_agent
from tests.integration.management._change_request_world import (
    ADMIN,
    BASE_URL,
    VIEWER,
    World,
    agent_rows,
    isolated_world,
    members_of,
    versions_of,
)

TEAM_USER: Final = UserAPIKeyAuth(user_id="ana", team_id="team-a")


def _rollback(agent_id: str, version: int) -> RollbackRequest:
    return RollbackRequest(resource_type="agent", resource_id=agent_id, version=version)


def _stored_config(agent_id: str, version: int) -> object:
    rows: Final = read_rows(
        'SELECT config FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s AND version = %s::integer',
        (agent_id, str(version)),
    )
    return rows[0]["config"]


async def _patched(world: World, agent_id: str, *changes: PatchAgentRequest) -> None:
    for change in changes:
        await AgentRegistry().patch_agent_in_db(agent_id, change, world.client, updated_by="root")


@pytest.mark.asyncio
@settings(max_examples=16, deadline=None)
@given(limits=st.lists(st.none() | st.integers(0, 10000), min_size=2, max_size=6), index=st.integers(0, 5))
async def test_rollback_appends_the_chosen_snapshot_without_changing_earlier_versions(
    limits: Sequence[int | None], index: int
) -> None:
    target: Final = index % len(limits)
    with pytest.MonkeyPatch.context() as patch:
        async with isolated_world(patch) as world:
            agent_id: Final = await world.admin_agent({"tpm_limit": limits[0]})
            await _patched(world, agent_id, *(PatchAgentRequest(tpm_limit=limit) for limit in limits[1:]))
            rolled: Final = await world.engine.rollback(ADMIN, _rollback(agent_id, target + 1), BASE_URL)
            history: Final = await world.engine.history(ADMIN, agent_id, BASE_URL)
            live: Final = agent_rows(agent_id)
            lineage: Final = read_rows(
                'SELECT made_from, restored_from FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s ORDER BY version',
                (agent_id,),
            )
    assert lineage == [
        *({"made_from": i or None, "restored_from": None} for i in range(len(limits))),
        {"made_from": len(limits), "restored_from": target + 1},
    ]
    assert isinstance(rolled, Proposal)
    assert not isinstance(history, Refusal)
    assert history[-1] == rolled
    assert rolled.restored_from == target + 1
    assert rolled.config == history[target].config
    expected: Final = [*limits, limits[target]]
    assert [(row.version, row.config and row.config["tpm_limit"]) for row in history] == list(enumerate(expected, 1))
    assert (live[0]["version"], live[0]["tpm_limit"]) == (len(expected), limits[target])


@pytest.mark.asyncio
async def test_restoring_unset_limits_preserves_spend_and_the_entire_history(monkeypatch: pytest.MonkeyPatch) -> None:
    limits: Final[PatchAgentRequest] = {
        "tpm_limit": 11,
        "rpm_limit": 12,
        "session_tpm_limit": 13,
        "session_rpm_limit": 14,
    }
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent()
        await _patched(world, agent_id, limits, {"tpm_limit": 15})
        write_rows('UPDATE "LiteLLM_AgentsTable" SET spend = 3.25 WHERE agent_id = %s', (agent_id,))
        previous: Final = tuple(_stored_config(agent_id, version) for version in (1, 2, 3))
        restored: Final = await world.engine.rollback(ADMIN, _rollback(agent_id, 1), BASE_URL)
        assert isinstance(restored, Proposal) and (restored.version, restored.made_from, restored.restored_from) == (
            4,
            3,
            1,
        )
        assert tuple(_stored_config(agent_id, version) for version in (1, 2, 3, 4)) == (*previous, previous[0])
        assert read_rows(
            "SELECT version, spend, tpm_limit, rpm_limit, session_tpm_limit, session_rpm_limit "
            'FROM "LiteLLM_AgentsTable" WHERE agent_id = %s',
            (agent_id,),
        ) == [{"version": 4, "spend": 3.25, **dict.fromkeys(limits)}]


@pytest.mark.asyncio
async def test_only_rollback_restores_the_legacy_groups_saved_in_a_proposal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    update: Final = 'UPDATE "LiteLLM_AgentsTable" SET agent_access_groups = ARRAY[%s] WHERE agent_id = %s'
    groups: Final = 'SELECT agent_access_groups FROM "LiteLLM_AgentsTable" WHERE agent_id = %s'
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent()
        write_rows(update, ("first", agent_id))
        await _patched(world, agent_id, {"tpm_limit": 10})
        proposal: Final = await world.propose_rename(agent_id, f"next-{uuid.uuid4().hex}")
        saved: Final = read_rows(
            "SELECT config->'agent_access_groups' AS groups FROM \"LiteLLM_ResourceVersion\" WHERE id = %s",
            (proposal.id,),
        )
        assert saved == [{"groups": ["first"]}]
        write_rows(update, ("second", agent_id))
        result: Final = await world.deploy(proposal)
        assert isinstance(result, Refusal) and result.status_code == 409
        assert read_rows(groups, (agent_id,)) == [{"agent_access_groups": ["second"]}]
        assert agent_rows(agent_id)[0]["version"] == 2
        restored: Final = await world.engine.rollback(ADMIN, _rollback(agent_id, 2), BASE_URL)
        assert isinstance(restored, Proposal) and restored.version == 3
        assert read_rows(groups, (agent_id,)) == [{"agent_access_groups": ["first"]}]
        assert _stored_config(agent_id, 3) == _stored_config(agent_id, 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("malformed", [True, False])
async def test_rollback_keeps_live_groups_when_history_has_missing_or_malformed_groups(
    monkeypatch: pytest.MonkeyPatch, malformed: bool
) -> None:
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent()
        write_rows(
            """UPDATE "LiteLLM_ResourceVersion" SET config = (config - 'agent_access_groups') || %s
               WHERE resource_id = %s AND version = 1""",
            (Jsonb({"agent_access_groups": [1]} if malformed else {}), agent_id),
        )
        write_rows(
            """UPDATE "LiteLLM_AgentsTable" SET agent_access_groups = ARRAY['current'] WHERE agent_id = %s""",
            (agent_id,),
        )
        result: Final = await world.engine.rollback(ADMIN, _rollback(agent_id, 1), BASE_URL)
        if malformed:
            assert isinstance(result, Refusal) and result.status_code == 409
        else:
            assert isinstance(result, Proposal) and result.version == 2
            assert result.note == "This snapshot omitted legacy agent groups. The current groups were kept."
            history: Final = await world.engine.history(ADMIN, agent_id, BASE_URL)
            assert not isinstance(history, Refusal) and history[-1] == result
        assert read_rows(
            'SELECT agent_access_groups, version FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', (agent_id,)
        ) == [{"agent_access_groups": ["current"], "version": 1 if malformed else 2}]


@pytest.mark.asyncio
async def test_rollback_retries_after_a_failed_history_write_and_restores_the_json_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent({"litellm_params": {"model": "a2a/test", "extra_body": {"flag": 1}}})
        await _patched(world, agent_id, {"litellm_params": {"model": "a2a/test", "extra_body": {"flag": True}}})
        write_rows(
            'INSERT INTO "LiteLLM_ResourceVersion" (id, resource_type, resource_id, made_from, version, status, '
            "created_by, decided_by, decided_at) VALUES (%s, 'agent', %s, 2, 3, 'deployed', 'x', 'x', now())",
            (str(uuid.uuid4()), agent_id),
        )
        failed: Final = await world.engine.rollback(ADMIN, _rollback(agent_id, 1), BASE_URL)
        assert failed == Refusal(status_code=500, detail="Failed to record agent version")
        query: Final = """SELECT version, litellm_params #> '{extra_body,flag}' AS flag
            FROM "LiteLLM_AgentsTable" WHERE agent_id = %s"""
        before: Final = read_rows(query, (agent_id,))
        assert before[0]["version"] == 2 and before[0]["flag"] is True
        write_rows('DELETE FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s AND version = 3', (agent_id,))
        restored: Final = await world.engine.rollback(ADMIN, _rollback(agent_id, 1), BASE_URL)
        after: Final = read_rows(query, (agent_id,))
        assert isinstance(restored, Proposal) and restored.version == 3
        assert after == [{"version": 3, "flag": 1}] and type(after[0]["flag"]) is int
        assert _stored_config(agent_id, 3) == _stored_config(agent_id, 1)


@pytest.mark.asyncio
async def test_rollback_restores_a_plain_chat_agent_after_adding_a_card(monkeypatch: pytest.MonkeyPatch) -> None:
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent({"agent_card_params": {}, "litellm_params": {"model": "test"}})
        await _patched(world, agent_id, {"agent_card_params": {"name": "Test", "protocolVersion": "1.0"}})
        before: Final = versions_of(agent_id)
        restored: Final = await world.engine.rollback(ADMIN, _rollback(agent_id, 1), BASE_URL)
        assert isinstance(restored, Proposal) and restored.version == 3
        assert versions_of(agent_id)[:2] == before
        assert _stored_config(agent_id, 3) == _stored_config(agent_id, 1) != _stored_config(agent_id, 2)
        assert read_rows('SELECT agent_card_params FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', (agent_id,)) == [
            {"agent_card_params": {}}
        ]


@pytest.mark.asyncio
async def test_rollback_preserves_both_agents_when_a_config_agent_has_taken_the_old_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config: Final = new_agent("original")
    old_name: Final = config["agent_name"]
    registry: Final = AgentRegistry()
    monkeypatch.setattr(agent_resource, "global_agent_registry", registry)
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent({"agent_name": old_name})
        await _patched(world, agent_id, {"agent_name": f"renamed-{uuid.uuid4().hex}"})
        registry.load_agents_from_config([config])
        configured: Final = registry.get_agent_by_name(old_name)
        assert configured is not None
        before: Final = agent_rows(agent_id), versions_of(agent_id)
        result: Final = await world.engine.rollback(ADMIN, _rollback(agent_id, 1), BASE_URL)
        assert isinstance(result, Refusal)
        assert result.status_code == 400
        assert (agent_rows(agent_id), versions_of(agent_id)) == before
        assert registry.get_agent_list() == (configured,)


@pytest.mark.asyncio
async def test_rollback_returns_its_own_commit_even_if_another_admin_writes_before_the_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from prisma.models import LiteLLM_ResourceVersion

    async with isolated_world(monkeypatch) as world:

        class EditedImmediately(AgentResource):
            async def rollback(
                self, by: str, agent_id: str, config: SnapshotConfig, source_version: int
            ) -> LiteLLM_ResourceVersion | Refusal:
                result: Final = await super().rollback(by, agent_id, config, source_version)
                await AgentRegistry().patch_agent_in_db(agent_id, {"tpm_limit": 9}, world.client, "ben")
                return result

        engine: Final = ChangeRequests(world.client, {"agent": EditedImmediately(world.client)}, members_of)
        agent_id: Final = await world.admin_agent({"tpm_limit": 1})
        await _patched(world, agent_id, {"tpm_limit": 2})
        rolled: Final = await engine.rollback(ADMIN, _rollback(agent_id, 1), BASE_URL)
        live: Final = agent_rows(agent_id)
    assert isinstance(rolled, Proposal)
    assert (rolled.version, rolled.decided_by, rolled.config and rolled.config["tpm_limit"]) == (3, "root", 1)
    assert (live[0]["version"], live[0]["tpm_limit"]) == (4, 9)


@pytest.mark.asyncio
@pytest.mark.parametrize("deleted", [True, False], ids=("delete", "update"))
async def test_a_rollback_conflicts_if_the_live_agent_changes_during_the_write(
    monkeypatch: pytest.MonkeyPatch, deleted: bool
) -> None:
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent({"tpm_limit": 1})
        await _patched(world, agent_id, {"tpm_limit": 2})

        async def cancel_rollback(task: asyncio.Future[object]) -> None:
            _ = task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        async with AsyncExitStack() as cleanup:
            with psycopg.connect(os.environ["DATABASE_URL"]) as writer:
                writer.execute(
                    'DELETE FROM "LiteLLM_AgentsTable" WHERE agent_id = %s'
                    if deleted
                    else 'UPDATE "LiteLLM_AgentsTable" SET version = 3, tpm_limit = 3 WHERE agent_id = %s',
                    (agent_id,),
                )
                rollback: Final = asyncio.ensure_future(world.engine.rollback(ADMIN, _rollback(agent_id, 1), BASE_URL))
                cleanup.push_async_callback(cancel_rollback, rollback)
                await asyncio.to_thread(
                    eventually,
                    lambda: read_rows(
                        "SELECT 1 FROM pg_stat_activity WHERE %s::integer = ANY(pg_blocking_pids(pid))",
                        (str(writer.info.backend_pid),),
                    ),
                    bool,
                )
            result: Final = await rollback
        versions: Final = versions_of(agent_id)
        live: Final = agent_rows(agent_id)
    assert isinstance(result, Refusal)
    assert result.status_code == 409
    assert [version[0] for version in versions] == [1, 2]
    assert [row["tpm_limit"] for row in live] == ([] if deleted else [3])


@pytest.mark.asyncio
async def test_history_lists_every_deployed_version_oldest_first_for_a_proxy_admin_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent()
        write_rows('UPDATE "LiteLLM_AgentsTable" SET version = 0 WHERE agent_id = %s', (agent_id,))
        write_rows('DELETE FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s', (agent_id,))
        await _patched(world, agent_id, {"tpm_limit": 1}, {"tpm_limit": 2}, {"tpm_limit": 3}, {"tpm_limit": 4})
        history: Final = await world.engine.history(ADMIN, agent_id, BASE_URL)
        refused: Final = [await world.engine.history(caller, agent_id, BASE_URL) for caller in (TEAM_USER, VIEWER)]
    assert not isinstance(history, Refusal)
    assert [(version.version, version.status) for version in history] == [(n, "deployed") for n in range(5)]
    assert [version.config["tpm_limit"] for version in history if version.config is not None] == [None, 1, 2, 3, 4]
    assert [refusal.status_code for refusal in refused if isinstance(refusal, Refusal)] == [403, 403]


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["test\x00agent", "test\udfffagent"])
async def test_invalid_id_has_no_history_or_rollback_target(monkeypatch: pytest.MonkeyPatch, missing: str) -> None:
    async with isolated_world(monkeypatch) as world:
        history: Final = await world.engine.history(ADMIN, missing, BASE_URL)
        rollback: Final = await world.engine.rollback(ADMIN, _rollback(missing, 1), BASE_URL)
    assert history == ()
    assert rollback == Refusal(status_code=404, detail="Resource not found")


@pytest.mark.asyncio
async def test_a_deep_deployed_snapshot_remains_readable_after_the_agent_is_deleted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params: Final = '{"metadata":' + '{"setting":' * 126 + '"retained"' + "}" * 127
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent()
        await AgentRegistry().delete_agent_from_db(agent_id, world.client, deleted_by="root")
        write_rows(
            """UPDATE "LiteLLM_ResourceVersion" SET config = jsonb_set(config, '{litellm_params}', %s::jsonb)
               WHERE resource_id = %s AND version = 1""",
            (params, agent_id),
        )
        history: Final = await world.engine.history(ADMIN, agent_id, BASE_URL)
        rollback: Final = await world.engine.rollback(ADMIN, _rollback(agent_id, 1), BASE_URL)
        stored: Final = read_rows(
            """SELECT version, config->'litellm_params' = %s::jsonb AS intact
               FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s ORDER BY version""",
            (params, agent_id),
        )
    assert not isinstance(history, Refusal)
    original, deleted = history
    assert original.version == 1 and original.config is not None
    assert REDACTED_BY_LITELM_STRING in original.model_dump_json() and "retained" not in original.model_dump_json()
    assert deleted.version == 2 and deleted.config is None
    assert rollback == Refusal(status_code=400, detail=f"Agent {agent_id} was deleted, so it cannot be rolled back")
    assert stored == [{"version": 1, "intact": True}, {"version": 2, "intact": None}]


@pytest.mark.asyncio
async def test_a_rollback_writes_the_old_config_as_the_next_version_and_keeps_stored_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret: Final = "-".join(("stored", "provider", "credential"))
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent({"litellm_params": {"model": "a2a/upstream", "api_key": secret}})
        await _patched(world, agent_id, {"tpm_limit": 5}, {"tpm_limit": 6, "rpm_limit": 9}, {"tpm_limit": 7})
        rolled: Final = await world.engine.rollback(ADMIN, _rollback(agent_id, 2), BASE_URL)
        written: Final = read_rows(
            'SELECT version, tpm_limit, rpm_limit, litellm_params FROM "LiteLLM_AgentsTable" WHERE agent_id = %s',
            (agent_id,),
        )
        versions: Final = versions_of(agent_id)
        second: Final = _stored_config(agent_id, 2)
        fifth: Final = _stored_config(agent_id, 5)
    assert isinstance(rolled, Proposal)
    assert (rolled.version, rolled.status, rolled.decided_by) == (5, "deployed", "root")
    assert rolled.config is not None
    assert rolled.config["litellm_params"] == {"model": "a2a/upstream", "api_key": REDACTED_BY_LITELM_STRING}
    assert written == [
        {
            "version": 5,
            "tpm_limit": 5,
            "rpm_limit": None,
            "litellm_params": {"model": "a2a/upstream", "api_key": secret},
        }
    ]
    assert [version[0] for version in versions] == [1, 2, 3, 4, 5]
    assert fifth == second


@pytest.mark.asyncio
async def test_a_rollback_to_an_identity_that_can_no_longer_be_bound_is_the_writers_409_and_changes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client_id: Final = str(uuid.uuid4())
    identity: Final = {
        "provider": "microsoft_entra",
        "tenant_id": str(uuid.uuid4()),
        "client_id": client_id,
        "service_principal_id": str(uuid.uuid4()),
    }
    async with isolated_world(monkeypatch) as world:
        try:
            agent_id: Final = await world.admin_agent({"identity": identity})
            await AgentRegistry().patch_agent_in_db(agent_id, {"identity": None}, world.client, updated_by="root")
            write_rows('UPDATE "LiteLLM_RetiredAgentIdentity" SET agent_id = NULL WHERE client_id = %s', (client_id,))
            before: Final = (agent_rows(agent_id), versions_of(agent_id))
            refusal: Final = await world.engine.rollback(ADMIN, _rollback(agent_id, 1), BASE_URL)
            after: Final = (agent_rows(agent_id), versions_of(agent_id))
        finally:
            write_rows('DELETE FROM "LiteLLM_RetiredAgentIdentity" WHERE client_id = %s', (client_id,))
    assert isinstance(refusal, Refusal)
    assert refusal.status_code == 409
    assert after == before


@pytest.mark.asyncio
async def test_a_rollback_needs_a_proxy_admin_a_live_agent_and_a_version_that_holds_a_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with isolated_world(monkeypatch) as world:
        deleted_id: Final = await world.admin_agent()
        await AgentRegistry().delete_agent_from_db(deleted_id, world.client, deleted_by="root")
        live_id: Final = await world.admin_agent()
        await _patched(world, live_id, {"tpm_limit": 5})
        by_user: Final = await world.engine.rollback(TEAM_USER, _rollback(live_id, 1), BASE_URL)
        by_viewer: Final = await world.engine.rollback(VIEWER, _rollback(live_id, 1), BASE_URL)
        to_delete: Final = await world.engine.rollback(ADMIN, _rollback(deleted_id, 2), BASE_URL)
        of_deleted: Final = await world.engine.rollback(ADMIN, _rollback(deleted_id, 1), BASE_URL)
        unknown: Final = await world.engine.rollback(ADMIN, _rollback(live_id, 9), BASE_URL)
        versions: Final = versions_of(live_id)
    statuses: Final = [
        refusal.status_code if isinstance(refusal, Refusal) else None
        for refusal in (by_user, by_viewer, to_delete, of_deleted, unknown)
    ]
    assert statuses == [403, 403, 400, 400, 404]
    assert [version[0] for version in versions] == [1, 2]


def _litellm_params(agent_id: str) -> object:
    return read_rows('SELECT litellm_params FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', (agent_id,))[0][
        "litellm_params"
    ]


def _permission(agent_id: str) -> Sequence[Mapping[str, object]]:
    return read_rows(
        'SELECT p.object_permission_id, p.models, p.mcp_tool_permissions FROM "LiteLLM_AgentsTable" a '
        'LEFT JOIN "LiteLLM_ObjectPermissionTable" p USING (object_permission_id) WHERE a.agent_id = %s',
        (agent_id,),
    )


@pytest.mark.asyncio
async def test_a_rollback_that_would_keep_a_live_secret_the_target_does_not_hold_is_refused_and_writes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret: Final = "-".join(("live", "provider", "credential"))
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent(
            {"litellm_params": {"model": "a2a/upstream", "api_base": "https://93.184.215.14/v1"}}
        )
        live_params: Final = {
            "model": "a2a/upstream",
            "api_base": "https://93.184.215.15/v1",
            "api_key": secret,
        }
        await AgentRegistry().patch_agent_in_db(agent_id, {"litellm_params": live_params}, world.client, "root")
        before: Final = (_litellm_params(agent_id), agent_rows(agent_id), versions_of(agent_id))
        refusal: Final = await world.engine.rollback(ADMIN, _rollback(agent_id, 1), BASE_URL)
        after: Final = (_litellm_params(agent_id), agent_rows(agent_id), versions_of(agent_id))
    assert isinstance(refusal, Refusal)
    assert refusal.status_code == 409
    assert "litellm_params" in refusal.detail
    assert secret not in refusal.detail
    assert before[0] == live_params
    assert after == before


@pytest.mark.asyncio
async def test_a_rollback_restores_a_rotated_secret_exactly_as_the_stored_version_held_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first: Final = "-".join(("first", "provider", "credential"))
    second: Final = "-".join(("second", "provider", "credential"))
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent({"litellm_params": {"model": "a2a/upstream", "api_key": first}})
        await AgentRegistry().patch_agent_in_db(
            agent_id, {"litellm_params": {"model": "a2a/upstream", "api_key": second}}, world.client, "root"
        )
        rolled: Final = await world.engine.rollback(ADMIN, _rollback(agent_id, 1), BASE_URL)
        restored: Final = _litellm_params(agent_id)
        stored_first: Final = _stored_config(agent_id, 1)
        stored_third: Final = _stored_config(agent_id, 3)
    assert isinstance(rolled, Proposal)
    assert rolled.version == 3
    assert restored == {"model": "a2a/upstream", "api_key": first}
    assert stored_third == stored_first


@pytest.mark.asyncio
async def test_a_rollback_to_a_version_without_an_object_permission_is_refused_since_the_writers_cannot_clear_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with ExitStack() as cleanup:
        async with isolated_world(monkeypatch) as world:
            agent_id: Final = await world.admin_agent()
            await AgentRegistry().patch_agent_in_db(
                agent_id, {"object_permission": {"models": ["gpt-a"]}}, world.client, "root"
            )
            cleanup.callback(
                write_rows,
                'DELETE FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = %s',
                (_permission(agent_id)[0]["object_permission_id"],),
            )
            before: Final = (_permission(agent_id), agent_rows(agent_id), versions_of(agent_id))
            refusal: Final = await world.engine.rollback(ADMIN, _rollback(agent_id, 1), BASE_URL)
            after: Final = (_permission(agent_id), agent_rows(agent_id), versions_of(agent_id))
    assert isinstance(refusal, Refusal)
    assert refusal.status_code == 409
    assert "object_permission" in refusal.detail
    assert before[0][0]["models"] == ["gpt-a"]
    assert after == before


@pytest.mark.asyncio
@pytest.mark.parametrize("future_live", [True, False])
async def test_rename_refuses_changed_or_unreadable_permissions_without_overwriting_them(
    monkeypatch: pytest.MonkeyPatch, future_live: bool
) -> None:
    future: Final = {"server": {"scope": "fake-future-marker"}}
    with ExitStack() as cleanup:
        async with isolated_world(monkeypatch) as world:
            agent_id: Final = await world.admin_agent(
                {"object_permission": {"mcp_tool_permissions": {"server": ["a"]}}}
            )
            permission_id: Final = _permission(agent_id)[0]["object_permission_id"]
            cleanup.callback(
                write_rows,
                'DELETE FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = %s',
                (permission_id,),
            )
            proposal: Final = await world.propose_rename(agent_id, f"renamed-{uuid.uuid4().hex}")
            if future_live:
                write_rows(
                    'UPDATE "LiteLLM_ObjectPermissionTable" SET mcp_tool_permissions = %s WHERE object_permission_id = %s',
                    (Jsonb(future), permission_id),
                )
            else:
                write_rows(
                    'UPDATE "LiteLLM_ResourceVersion" SET config = config || %s WHERE id = %s',
                    (Jsonb({"object_permission": {"mcp_tool_permissions": future}}), proposal.id),
                )
            before: Final = (agent_rows(agent_id), versions_of(agent_id))
            permission_before: Final = _permission(agent_id)
            refusal: Final = Refusal(status_code=409, detail="This release cannot compare the stored agent permissions")
            if future_live:
                assert await world.engine.rollback(ADMIN, _rollback(agent_id, 1), BASE_URL) == refusal
                assert (agent_rows(agent_id), versions_of(agent_id)) == before
                deployed: Final = await world.deploy(proposal)
                assert isinstance(deployed, Refusal) and deployed.status_code == 409
                assert (agent_rows(agent_id), versions_of(agent_id)) == before
            else:
                assert await world.deploy(proposal) == refusal
                assert (agent_rows(agent_id), versions_of(agent_id)) == before
            assert _permission(agent_id) == permission_before


@pytest.mark.asyncio
@pytest.mark.parametrize("config_changed", [False, True])
async def test_rollback_cannot_reintroduce_migrated_grants(
    monkeypatch: pytest.MonkeyPatch, config_changed: bool
) -> None:
    registry: Final = AgentRegistry()
    target: Final = f"target-{uuid.uuid4().hex}"
    registry.load_agents_from_config([{"agent_name": target, "agent_card_params": {"name": "A"}}])
    monkeypatch.setattr(agent_resource, "global_agent_registry", registry)
    ((legacy, stable),) = registry.config_agent_legacy_ids.items()
    with ExitStack() as cleanup:
        async with isolated_world(monkeypatch) as world:
            agent_id: Final = await world.admin_agent({"object_permission": {"agents": [legacy]}})
            cleanup.callback(
                write_rows,
                'DELETE FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = %s',
                (_permission(agent_id)[0]["object_permission_id"],),
            )
            await registry.migrate_legacy_grant_ids(world.client)
            if config_changed:
                registry.load_agents_from_config([{"agent_name": target, "agent_card_params": {"name": "B"}}])
                assert registry.get_agent_by_id(legacy) is None
            rolled: Final = await world.engine.rollback(ADMIN, _rollback(agent_id, 1), BASE_URL)
            assert rolled == Refusal(status_code=409, detail="This version contains migrated agent grants")
            restored: Final = await world.engine.rollback(ADMIN, _rollback(agent_id, 2), BASE_URL)
            assert isinstance(restored, Proposal) and restored.version == 3
            versions: Final = read_rows(
                "SELECT version, config->'object_permission'->'agents' AS grants "
                'FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s ORDER BY version',
                (agent_id,),
            )
    assert versions == [
        {"version": 1, "grants": [legacy]},
        {"version": 2, "grants": [stable]},
        {"version": 3, "grants": [stable]},
    ]


@pytest.mark.asyncio
async def test_a_rollback_across_an_object_permission_change_restores_the_stored_grants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with ExitStack() as cleanup:
        async with isolated_world(monkeypatch) as world:
            agent_id: Final = await world.admin_agent(
                {"object_permission": {"models": ["gpt-a"], "agents": ["existing-agent"]}}
            )
            cleanup.callback(
                write_rows,
                'DELETE FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = %s',
                (_permission(agent_id)[0]["object_permission_id"],),
            )
            await AgentRegistry().patch_agent_in_db(
                agent_id,
                {"object_permission": {"models": ["gpt-b"], "agents": ["another-agent"]}},
                world.client,
                "root",
            )
            changed: Final = _permission(agent_id)
            rolled: Final = await world.engine.rollback(ADMIN, _rollback(agent_id, 1), BASE_URL)
            restored: Final = _permission(agent_id)
            stored_first: Final = _stored_config(agent_id, 1)
            stored_third: Final = _stored_config(agent_id, 3)
    assert isinstance(rolled, Proposal)
    assert rolled.version == 3
    assert [row["models"] for row in changed] == [["gpt-b"]]
    assert [row["models"] for row in restored] == [["gpt-a"]]
    assert restored[0]["object_permission_id"] == changed[0]["object_permission_id"]
    assert stored_third == stored_first


@pytest.mark.asyncio
async def test_a_rollback_that_would_unbind_an_identity_and_disable_the_agent_is_refused_and_writes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client_id: Final = str(uuid.uuid4())
    identity: Final = EntraIdentityConfig(
        provider="microsoft_entra",
        tenant_id=str(uuid.uuid4()),
        client_id=client_id,
        service_principal_id=str(uuid.uuid4()),
    )

    def bound() -> Sequence[Mapping[str, object]]:
        return read_rows('SELECT active FROM "LiteLLM_AgentIdentity" WHERE client_id = %s', (client_id,))

    async with isolated_world(monkeypatch) as world:
        try:
            agent_id: Final = await world.admin_agent()
            await AgentRegistry().patch_agent_in_db(agent_id, {"identity": identity}, world.client, "root")
            before: Final = (bound(), agent_rows(agent_id), versions_of(agent_id))
            refusal: Final = await world.engine.rollback(ADMIN, _rollback(agent_id, 1), BASE_URL)
            after: Final = (bound(), agent_rows(agent_id), versions_of(agent_id))
        finally:
            write_rows('DELETE FROM "LiteLLM_RetiredAgentIdentity" WHERE client_id = %s', (client_id,))
    assert isinstance(refusal, Refusal)
    assert refusal.status_code == 409
    assert "enabled" in refusal.detail
    assert before[0] == [{"active": True}]
    assert after == before


@pytest.mark.asyncio
async def test_only_proposals_appear_in_review_even_if_a_direct_write_has_a_team(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent()
        team: Final = await world.team()
        write_rows('UPDATE "LiteLLM_ResourceVersion" SET team_id = %s WHERE resource_id = %s', (team, agent_id))
        history: Final = await world.engine.history(ADMIN, agent_id, BASE_URL)
        assert not isinstance(history, Refusal)
        direct: Final = await world.engine.get(ADMIN, history[0].id, BASE_URL)
        assert isinstance(direct, Refusal) and direct.status_code == 404
        proposal: Final = await world.propose_create(team)
        await world.deployed(proposal)
        assert isinstance(await world.engine.get(ADMIN, proposal.id, BASE_URL), Proposal)


@pytest.mark.asyncio
async def test_unknown_snapshot_formats_are_unreadable_and_cannot_be_applied(monkeypatch: pytest.MonkeyPatch) -> None:
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent()
        proposal: Final = await world.propose_rename(agent_id, f"next-{uuid.uuid4().hex}")
        write_rows('UPDATE "LiteLLM_ResourceVersion" SET schema_version = 2 WHERE resource_id = %s', (agent_id,))
        before: Final = (agent_rows(agent_id), versions_of(agent_id))
        shown: Final = await world.engine.get(ADMIN, proposal.id, BASE_URL)
        assert isinstance(shown, Proposal) and shown.config == {} and shown.out_of_date
        deploy: Final = await world.deploy(proposal)
        restore: Final = await world.engine.rollback(ADMIN, _rollback(agent_id, 1), BASE_URL)
        assert isinstance(deploy, Refusal) and deploy.status_code == 409
        assert isinstance(restore, Refusal) and restore.status_code == 409
        assert (agent_rows(agent_id), versions_of(agent_id)) == before


@pytest.mark.asyncio
async def test_rollback_cannot_reattach_an_access_group_that_has_been_deleted(monkeypatch: pytest.MonkeyPatch) -> None:
    async with isolated_world(monkeypatch) as world:
        group: Final = await create_access_group(
            AccessGroupCreateRequest(access_group_name=f"restore-{uuid.uuid4().hex}"), ADMIN
        )
        try:
            agent_id: Final = await world.admin_agent({"access_group_ids": [group.access_group_id]})
            valid: Final = await world.engine.rollback(ADMIN, _rollback(agent_id, 1), BASE_URL)
            assert isinstance(valid, Proposal) and valid.config is not None
            assert valid.config["access_group_ids"] == [group.access_group_id]
        finally:
            await delete_access_group(group.access_group_id, ADMIN)
        before: Final = (agent_rows(agent_id), versions_of(agent_id))
        refused: Final = await world.engine.rollback(ADMIN, _rollback(agent_id, 1), BASE_URL)
        assert refused == Refusal(status_code=409, detail="This version refers to a deleted access group")
        assert (agent_rows(agent_id), versions_of(agent_id)) == before


@pytest.mark.asyncio
async def test_rollback_restores_deep_agent_settings_without_truncation(monkeypatch: pytest.MonkeyPatch) -> None:
    params: Final = '{"metadata":' + '{"setting":' * 126 + '"retained"' + "}" * 127
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent()
        write_rows(
            """UPDATE "LiteLLM_ResourceVersion" SET config = jsonb_set(config, '{litellm_params}', %s::jsonb)
               WHERE resource_id = %s AND version = 1""",
            (params, agent_id),
        )
        restored: Final = await world.engine.rollback(ADMIN, _rollback(agent_id, 1), BASE_URL)
        assert isinstance(restored, Proposal) and restored.version == 2
        assert read_rows(
            """SELECT litellm_params = %s::jsonb AS intact FROM "LiteLLM_AgentsTable" WHERE agent_id = %s""",
            (params, agent_id),
        ) == [{"intact": True}]
        assert _stored_config(agent_id, 1) == _stored_config(agent_id, 2)
