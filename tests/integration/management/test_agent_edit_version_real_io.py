from typing import Final

import httpx
import pytest
from fastapi import FastAPI

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.agent_endpoints import endpoints
from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from tests.integration._support.database import read_rows
from tests.integration.management._change_request_routed_world import routed_world
from tests.integration.management._change_request_world import ADMIN, CARD


@pytest.mark.asyncio
async def test_an_edit_uses_the_version_of_the_card_returned_by_the_writer(monkeypatch: pytest.MonkeyPatch) -> None:
    async with routed_world(monkeypatch) as world:
        agent_id: Final = await world.admin_agent()
        team: Final = await world.team([{"user_id": "ana", "role": "user"}])
        author: Final = UserAPIKeyAuth(user_id="ana", team_id=team, user_role=LitellmUserRoles.INTERNAL_USER)
        app: Final = FastAPI()
        app.include_router(endpoints.router)
        app.dependency_overrides[user_api_key_auth] = lambda: ADMIN
        registry: Final = AgentRegistry()
        monkeypatch.setattr(endpoints, "AGENT_REGISTRY", registry)
        await registry.apply_deploy(agent_id, world.client)
        cached: Final = registry.get_agent_by_id(agent_id)
        assert cached is not None
        registry.load_agents_from_config(
            [
                {"agent_name": cached.agent_name, "agent_card_params": CARD},
                {"agent_name": "config-only", "agent_card_params": CARD},
            ]
        )
        configured: Final = registry.get_agent_by_name("config-only")
        assert configured is not None
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway.example") as api:
            static: Final = await api.get(f"/v1/agents/{configured.agent_id}")
            assert static.status_code == 200, static.text
            assert "x-litellm-agent-version" not in static.headers
            before: Final = await api.get(f"/v1/agents/{agent_id}")
            assert before.status_code == 200, before.text
            assert before.headers.get("x-litellm-agent-version") == "1"
            skill: Final = {"id": "billing", "name": "Billing", "description": "Invoice", "tags": ["finance"]}
            await AgentRegistry().patch_agent_in_db(
                agent_id, {"agent_card_params": {**CARD, "skills": [skill]}}, world.client, "root"
            )
            after: Final = await api.get(f"/v1/agents/{agent_id}")
            assert after.status_code == 200, after.text
            assert after.headers.get("x-litellm-agent-version") == "2"
            assert after.json()["agent_card_params"]["skills"][0]["id"] == "billing"
        async with world.signed_in(author) as client:
            stale: Final = await client.post(
                "/v1/change_requests",
                json={
                    "resource_type": "agent",
                    "resource_id": agent_id,
                    "expected_version": int(before.headers["x-litellm-agent-version"]),
                    "change": {"agent_card_patch": {"skills": []}},
                },
            )
            assert stale.status_code == 409, stale.text
            assert not read_rows(
                'SELECT id FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s AND from_proposal', (agent_id,)
            )
