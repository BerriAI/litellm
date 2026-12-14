from typing import Final

import pytest

from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_ObjectPermissionTable, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.auth.agent_permission_handler import AgentRequestHandler
from litellm.proxy.change_requests.types import Refusal
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from tests.integration._support.database import write_rows
from tests.integration.management._change_request_world import agent_rows, isolated_world, team_agents, versions_of


@pytest.mark.asyncio
async def test_a_team_with_a_warm_cache_reaches_the_agent_a_deploy_granted_it_and_keeps_its_old_agents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with isolated_world(monkeypatch) as world:
        existing: Final = await world.admin_agent()
        other: Final = await world.admin_agent()
        team_id: Final = await world.team(agents=[existing])
        member: Final = UserAPIKeyAuth(user_id="ana", team_id=team_id)
        warmed: Final = await AgentRequestHandler.is_agent_allowed(existing, member)
        proposal: Final = await world.propose_create(team_id)
        await world.deployed(proposal)
        reaches_new: Final = await AgentRequestHandler.is_agent_allowed(proposal.resource_id, member)
        reaches_existing: Final = await AgentRequestHandler.is_agent_allowed(existing, member)
        reaches_other: Final = await AgentRequestHandler.is_agent_allowed(other, member)
    assert warmed is True
    assert reaches_new is True
    assert reaches_existing is True
    assert reaches_other is False


@pytest.mark.asyncio
async def test_a_peer_with_the_previous_team_grant_can_serve_the_first_request_after_deploy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", {"enable_change_requests": True})
    async with isolated_world(monkeypatch) as world:
        existing: Final = await world.admin_agent()
        team_id: Final = await world.team(agents=[existing])
        member: Final = UserAPIKeyAuth(user_id="ana", team_id=team_id)
        limited: Final = UserAPIKeyAuth(
            user_id="ana",
            team_id=team_id,
            object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="limited", agents=[existing]),
        )
        proposal: Final = await world.propose_create(team_id)
        monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
        before: Final = await AgentRequestHandler.is_agent_allowed(proposal.resource_id, member)
        with monkeypatch.context() as writer:
            writer.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
            await world.deployed(proposal)
        after: Final = await AgentRequestHandler.is_agent_allowed(proposal.resource_id, member)
        limited_access: Final = await AgentRequestHandler.is_agent_allowed(proposal.resource_id, limited)
    assert before is False
    assert after is True
    assert limited_access is False


@pytest.mark.asyncio
async def test_default_deny_allows_the_first_agent_only_for_its_receiving_team(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        proxy_server, "general_settings", {"enable_change_requests": True, "agent_access_default_deny": True}
    )
    async with isolated_world(monkeypatch) as world:
        team: Final = await world.team()
        member: Final = UserAPIKeyAuth(user_id="ana", team_id=team)
        outsider: Final = UserAPIKeyAuth(user_id="ben", team_id=await world.team())
        proposal: Final = await world.propose_create(team)
        assert not await AgentRequestHandler.is_agent_allowed(proposal.resource_id, member)
        await world.deployed(proposal)
        assert await AgentRequestHandler.is_agent_allowed(proposal.resource_id, member)
        assert not await AgentRequestHandler.is_agent_allowed(proposal.resource_id, outsider)


@pytest.mark.asyncio
async def test_default_deny_does_not_narrow_a_previously_scoped_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        proxy_server, "general_settings", {"enable_change_requests": True, "agent_access_default_deny": True}
    )
    async with isolated_world(monkeypatch) as world:
        team: Final = await world.team()
        proposal: Final = await world.propose_create(team)
        write_rows(
            'INSERT INTO "LiteLLM_VerificationToken" (token, team_id, access_group_ids, updated_at) '
            "VALUES (%s, %s, ARRAY['existing-group'], now())",
            (proposal.id, team),
        )
        world.cleanup.callback(write_rows, 'DELETE FROM "LiteLLM_VerificationToken" WHERE token = %s', (proposal.id,))
        result: Final = await world.deploy(proposal)
        assert isinstance(result, Refusal) and result.status_code == 409
        assert agent_rows(proposal.resource_id) == []
        assert team_agents(team) is None
        assert versions_of(proposal.resource_id) == [(None, "proposed", None, "ana", None, True)]


@pytest.mark.asyncio
async def test_a_first_team_grant_preserves_the_scope_of_a_members_personal_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm

    monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", True)
    monkeypatch.setattr(
        proxy_server, "general_settings", {"enable_change_requests": True, "agent_access_default_deny": True}
    )
    async with isolated_world(monkeypatch) as world:
        team: Final = await world.team()
        proposal: Final = await world.propose_create(team)
        write_rows(
            'INSERT INTO "LiteLLM_UserTable" (user_id, teams, updated_at) VALUES (%s, ARRAY[%s], now())',
            (proposal.id, team),
        )
        world.cleanup.callback(write_rows, 'DELETE FROM "LiteLLM_UserTable" WHERE user_id = %s', (proposal.id,))
        write_rows(
            'INSERT INTO "LiteLLM_VerificationToken" (token, user_id, access_group_ids, updated_at) '
            "VALUES (%s, %s, ARRAY['existing-group'], now())",
            (proposal.id, proposal.id),
        )
        world.cleanup.callback(write_rows, 'DELETE FROM "LiteLLM_VerificationToken" WHERE token = %s', (proposal.id,))
        result: Final = await world.deploy(proposal)
        assert isinstance(result, Refusal) and result.status_code == 409
        assert agent_rows(proposal.resource_id) == []
        assert team_agents(team) is None
