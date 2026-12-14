import os
import uuid
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import ExitStack, asynccontextmanager
from dataclasses import dataclass
from typing import Final

import httpx
import pytest
from fastapi import FastAPI

from litellm.proxy import proxy_server
from litellm.proxy._types import ProxyException, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry, global_agent_registry
from litellm.proxy.agent_endpoints.endpoints import router as agent_router
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.change_requests.routes import router
from litellm.proxy.utils import PrismaClient
from litellm.repositories.database import Database
from litellm.types.agents import AgentConfig
from tests.integration._support.database import read_rows, write_rows
from tests.integration._support.prisma_clients import connected_prisma, connected_proxy_prisma
from tests.integration.management._change_request_world import CARD


@dataclass(frozen=True)
class RoutedWorld:
    client: PrismaClient
    cleanup: ExitStack

    async def team(self, members: Sequence[Mapping[str, str]], agents: Sequence[str] | None = None) -> str:
        from prisma import Json
        from prisma.types import LiteLLM_TeamTableCreateInput

        team_id: Final = f"cr-routed-{uuid.uuid4().hex}"
        data: Final[LiteLLM_TeamTableCreateInput] = {
            "team_id": team_id,
            "members_with_roles": Json([dict(member) for member in members]),
            **({"object_permission": {"create": {"agents": list(agents)}}} if agents is not None else {}),
        }
        async with connected_prisma(os.environ["DATABASE_URL"]) as db:
            await db.litellm_teamtable.create(data=data)
        self.cleanup.callback(_remove_team, team_id)
        return team_id

    async def admin_agent(self) -> str:
        created: Final = await AgentRegistry().add_agent_to_db(new_agent(), self.client, created_by="root")
        self.cleanup.callback(_remove_agent, created.agent_id)
        return created.agent_id

    @asynccontextmanager
    async def signed_in(self, caller: UserAPIKeyAuth) -> AsyncGenerator[httpx.AsyncClient]:
        app: Final = FastAPI()
        app.include_router(router)
        app.include_router(agent_router)

        app.exception_handler(ProxyException)(proxy_server.openai_exception_handler)
        assert callable(user_api_key_auth)
        app.dependency_overrides[user_api_key_auth] = lambda: caller
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gateway.example"
        ) as client:
            yield client


def new_agent(name_prefix: str = "cr-routed") -> AgentConfig:
    return {
        "agent_name": f"{name_prefix}-{uuid.uuid4().hex}",
        "agent_card_params": CARD.copy(),
    }


@asynccontextmanager
async def routed_world(
    monkeypatch: pytest.MonkeyPatch, settings: Mapping[str, object] | None = None
) -> AsyncGenerator[RoutedWorld]:
    monkeypatch.setattr(proxy_server, "general_settings", {"enable_change_requests": True, **(settings or {})})
    monkeypatch.setattr(global_agent_registry, "agent_list", [])
    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        database: Final = await Database.open(
            client, os.environ["DATABASE_URL"], None, writer_connections=2, reader_connections=0
        )
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        with ExitStack() as cleanup:
            try:
                yield RoutedWorld(client, cleanup)
            finally:
                await database.aclose()


def _remove_agent(agent_id: str) -> None:
    write_rows('DELETE FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', (agent_id,))
    write_rows('DELETE FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s', (agent_id,))


def _remove_team(team_id: str) -> None:
    proposed: Final = 'SELECT resource_id FROM "LiteLLM_ResourceVersion" WHERE team_id = %s'
    write_rows(f'DELETE FROM "LiteLLM_AgentsTable" WHERE agent_id IN ({proposed})', (team_id,))
    write_rows(f'DELETE FROM "LiteLLM_ResourceVersion" WHERE resource_id IN ({proposed})', (team_id,))
    write_rows('DELETE FROM "LiteLLM_ResourceVersion" WHERE team_id = %s', (team_id,))
    permissions: Final = read_rows(
        'SELECT object_permission_id FROM "LiteLLM_TeamTable" WHERE team_id = %s', (team_id,)
    )
    write_rows('DELETE FROM "LiteLLM_TeamTable" WHERE team_id = %s', (team_id,))
    for permission in permissions:
        write_rows(
            'DELETE FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = %s',
            (permission["object_permission_id"],),
        )
