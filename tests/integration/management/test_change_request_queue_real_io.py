import uuid
from typing import Final

import pytest

from litellm.proxy import proxy_server
from litellm.proxy._types import UI_TEAM_ID, LiteLLM_ObjectPermissionTable, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
from litellm.proxy.change_requests.types import Proposal, ProposalStatus, ProposeRequest
from litellm.types.agents import AgentKillSwitchConfig
from tests.integration._support.database import write_rows
from tests.integration.management._change_request_world import ADMIN, BASE_URL, KILL_SWITCH, VIEWER, isolated_world


@pytest.mark.asyncio
@pytest.mark.parametrize("reviewer", (ADMIN, VIEWER), ids=("admin", "viewer"))
async def test_the_review_queue_compares_against_the_writer_even_when_the_registry_lags(
    monkeypatch: pytest.MonkeyPatch,
    reviewer: UserAPIKeyAuth,
) -> None:
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent({"static_headers": {"Authorization": "fake-header"}})
        proposal: Final = await world.propose_rename(agent_id, f"proposed-{uuid.uuid4().hex}")
        create: Final = await world.propose_create(await world.team())
        renamed: Final = f"live-{uuid.uuid4().hex}"
        registry: Final = AgentRegistry()
        await registry.patch_agent_in_db(agent_id, {"agent_name": renamed}, world.client, "root")
        queue: Final = await world.engine.list(reviewer, "proposed", BASE_URL)
        assert next(item for item in queue if item.id == create.id).live_config is None
        review: Final = next(item for item in queue if item.id == proposal.id)
        assert review.out_of_date
        assert review.live_config is not None
        assert review.live_config["agent_name"] == renamed
        assert review.live_config["static_headers"] is None
        assert review.hidden_changes == ()
        assert "fake-header" not in review.model_dump_json()
        mine: Final = await world.engine.list(UserAPIKeyAuth(user_id="ana"), "proposed", BASE_URL)
        assert next(item for item in mine if item.id == proposal.id).live_config is None
        await registry.delete_agent_from_db(agent_id, world.client, "root")
        deleted: Final = await world.engine.list(ADMIN, "proposed", BASE_URL)
        assert next(item for item in deleted if item.id == proposal.id).live_config is None


@pytest.mark.asyncio
@pytest.mark.parametrize("reviewer", (ADMIN, VIEWER), ids=("admin", "viewer"))
async def test_review_distinguishes_hidden_changes_from_unchanged_headers(
    monkeypatch: pytest.MonkeyPatch, reviewer: UserAPIKeyAuth
) -> None:
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent()
        proposal: Final = await world.propose(
            ProposeRequest(
                resource_type="agent",
                resource_id=agent_id,
                change={"agent_name": "fake-rename", "static_headers": {"fake-name": "fake-value"}},
            )
        )
        await AgentRegistry().patch_agent_in_db(
            agent_id,
            {
                "kill_switch": AgentKillSwitchConfig.model_validate(KILL_SWITCH),
                "object_permission": {"agents": ["fake-other"]},
            },
            world.client,
            "root",
        )
        write_rows(
            'INSERT INTO "LiteLLM_AgentIdentity" (agent_id, provider, issuer, tenant_id, client_id, revision) '
            "VALUES (%s, 'okta', 'https://fake.example.com/oauth2/default', 'fake.example.com', %s, 'fake-revision')",
            (agent_id, f"fake-client-{agent_id}"),
        )
        queue: Final = await world.engine.list(reviewer, "proposed", BASE_URL)
        review: Final = next(item for item in queue if item.id == proposal.id)
        assert review.hidden_changes == ("static_headers", "identity", "kill_switch", "object_permission")
        assert "fake-name" not in review.model_dump_json()
        assert "fake-value" not in review.model_dump_json()
        mine: Final = await world.engine.list(UserAPIKeyAuth(user_id="ana"), "proposed", BASE_URL)
        assert next(item for item in mine if item.id == proposal.id).hidden_changes == ()


@pytest.mark.asyncio
async def test_dashboard_retries_only_show_the_current_name_of_reachable_agents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with isolated_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent({"static_headers": {"Authorization": "fake-header"}})
        other: Final = await world.admin_agent()
        hidden: Final = await world.propose_rename(other, "proposed-other")
        deletion: Final = ProposeRequest(resource_type="agent", resource_id=agent_id, change=None)
        stale: Final = await world.propose(deletion)
        rejected: Final = await world.propose(deletion)
        await world.engine.reject(ADMIN, rejected.id, "revise", BASE_URL)
        registry: Final = AgentRegistry()
        name: Final = f"renamed-{uuid.uuid4().hex}"
        await registry.patch_agent_in_db(agent_id, {"agent_name": name}, world.client, "root")
        await registry.patch_agent_in_db(other, {"agent_name": f"other-{uuid.uuid4().hex}"}, world.client, "root")
        member: Final = UserAPIKeyAuth(
            user_id="ana",
            team_id=UI_TEAM_ID,
            user_role=LitellmUserRoles.INTERNAL_USER,
            object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="test-permission", agents=[agent_id]),
        )
        mine: Final = {item.id: item for item in await world.engine.list(member, None, BASE_URL)}
        assert mine[stale.id].out_of_date and mine[rejected.id].out_of_date
        assert mine[stale.id].live_config == mine[rejected.id].live_config == {"agent_name": name}
        assert mine[hidden.id].live_config is None
        await registry.delete_agent_from_db(agent_id, world.client, "root")
        deleted: Final = await world.engine.list(member, None, BASE_URL)
        assert next(item for item in deleted if item.id == stale.id).live_config is None


@pytest.mark.asyncio
async def test_dashboard_retries_include_agents_granted_to_a_real_team(monkeypatch: pytest.MonkeyPatch) -> None:
    async with isolated_world(monkeypatch) as world:
        author: Final = f"author-{uuid.uuid4().hex}"
        agent_id: Final = await world.admin_agent()
        team_id: Final = await world.team(agents=[agent_id], admin=author)
        write_rows(
            'INSERT INTO "LiteLLM_UserTable" (user_id, teams, models) VALUES (%s, ARRAY[%s], ARRAY[]::text[])',
            (author, team_id),
        )
        world.cleanup.callback(write_rows, 'DELETE FROM "LiteLLM_UserTable" WHERE user_id = %s', (author,))
        deletion: Final = ProposeRequest(resource_type="agent", resource_id=agent_id, change=None)
        rejected: Final = await world.propose(deletion, team_id, author)
        await world.engine.reject(ADMIN, rejected.id, "revise", BASE_URL)
        monkeypatch.setattr(proxy_server, "general_settings", {"agent_access_default_deny": True})
        caller: Final = UserAPIKeyAuth(user_id=author, team_id=UI_TEAM_ID, user_role=LitellmUserRoles.INTERNAL_USER)
        mine: Final = await world.engine.list(caller, None, BASE_URL)
        retry: Final = next(item for item in mine if item.id == rejected.id)
        assert retry.live_config is not None and retry.live_config["agent_name"]


@pytest.mark.asyncio
@pytest.mark.parametrize("create", [False, True], ids=("edit", "create"))
@pytest.mark.parametrize("status", (None, "proposed"))
async def test_pending_header_warnings_agree_in_detail_and_both_lists(
    monkeypatch: pytest.MonkeyPatch, create: bool, status: ProposalStatus | None
) -> None:
    async with isolated_world(monkeypatch) as world:
        request: Final = ProposeRequest(
            resource_type="agent",
            resource_id=None if create else await world.admin_agent(),
            change={"agent_name": f"review-{uuid.uuid4().hex}", "static_headers": {"X-Location": "room-1"}},
        )
        proposal: Final = await world.propose(request, await world.team())
        detail: Final = await world.engine.get(ADMIN, proposal.id, BASE_URL)
        assert isinstance(detail, Proposal)
        assert detail.hidden_changes == ("static_headers",)
        assert "room-1" not in detail.model_dump_json()
        queue: Final = await world.engine.list(ADMIN, status, BASE_URL)
        assert next(item for item in queue if item.id == proposal.id) == detail


@pytest.mark.asyncio
@pytest.mark.parametrize("preload", [False, True], ids=["cached-miss", "cached-agent"])
async def test_a_peer_invokes_the_current_deployment_without_waiting_for_reload(
    monkeypatch: pytest.MonkeyPatch, preload: bool
) -> None:
    from litellm.proxy.agent_endpoints import agent_registry
    from litellm.proxy.common_utils.registry_read_through import get_agent_with_read_through

    async with isolated_world(monkeypatch) as world:
        monkeypatch.setattr(proxy_server, "prisma_client", world.client)
        monkeypatch.setattr(proxy_server, "general_settings", {"enable_change_requests": True})
        monkeypatch.setattr(proxy_server, "store_model_in_db", True)
        peer: Final = AgentRegistry()
        monkeypatch.setattr(agent_registry, "global_agent_registry", peer)
        proposal: Final = await world.propose_create(await world.team())
        target: Final = proposal.resource_id
        if not preload:
            assert await get_agent_with_read_through(target) is None
        await world.deployed(proposal)
        current: Final = await get_agent_with_read_through(target)
        assert current is not None
        peer.register_agent_from_db(current.model_dump())
        renamed: Final = f"revised-{target}"
        await world.deployed(await world.propose_rename(target, renamed))
        updated: Final = await get_agent_with_read_through(target)
        assert updated is not None and updated.agent_name == renamed
        assert await get_agent_with_read_through(current.agent_name) is None
        await AgentRegistry().delete_agent_from_db(target, world.client, "root")
        assert await get_agent_with_read_through(target) is None
