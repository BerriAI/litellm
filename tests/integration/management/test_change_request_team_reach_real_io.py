from typing import Final

import pytest
from integration.management._change_request_world import isolated_world

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.agent_endpoints.auth.agent_permission_handler import AgentRequestHandler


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
