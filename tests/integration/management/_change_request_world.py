import json
import os
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import ExitStack, asynccontextmanager
from dataclasses import dataclass
from typing import Final

import pytest
from integration._support.database import read_rows, write_rows

from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_TeamTable, LitellmUserRoles, Member, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry, global_agent_registry
from litellm.proxy.change_requests.agent_resource import AgentResource
from litellm.proxy.change_requests.engine import ChangeRequests
from litellm.proxy.change_requests.types import Proposal, ProposeRequest, Refusal
from litellm.proxy.utils import PrismaClient
from tests.integration._support.prisma_clients import connected_proxy_prisma

BASE_URL: Final = "http://gateway.example/"
CARD: Final = {"name": "Agent", "url": "https://93.184.215.14/a2a", "protocolVersion": "1.0"}
KILL_SWITCH: Final = {"url": "https://93.184.215.14/stop", "method": "POST"}
MEMBERS: Final = ({"user_id": "ana", "role": "user"}, {"user_id": "ben", "role": "user"})
ADMIN: Final = UserAPIKeyAuth(user_id="root", user_role=LitellmUserRoles.PROXY_ADMIN)
VIEWER: Final = UserAPIKeyAuth(user_id="viewer", user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY)


@dataclass(frozen=True)
class World:
    engine: ChangeRequests
    client: PrismaClient
    cleanup: ExitStack

    def track_agent(self, agent_id: str) -> None:
        self.cleanup.callback(write_rows, 'DELETE FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s', (agent_id,))
        self.cleanup.callback(write_rows, 'DELETE FROM "LiteLLM_AgentsTable" WHERE agent_id = %s', (agent_id,))

    async def team(self, *, agents: Sequence[str] | None = None, access_group: str | None = None) -> str:
        team_id: Final = f"cr-deploy-{uuid.uuid4().hex}"
        await self.client.db.litellm_teamtable.create(
            data={
                "team_id": team_id,
                "members_with_roles": json.dumps(MEMBERS),
                **({"object_permission": {"create": {"agents": list(agents)}}} if agents is not None else {}),
                **({"access_group_ids": [access_group]} if access_group is not None else {}),
            }
        )
        self.cleanup.callback(remove_team, team_id)
        return team_id

    async def admin_agent(self, fields: Mapping[str, object] | None = None) -> str:
        created: Final = await AgentRegistry().add_agent_to_db(
            {"agent_name": f"cr-deploy-{uuid.uuid4().hex}", "agent_card_params": CARD, **(fields or {})},
            self.client,
            created_by="root",
        )
        self.track_agent(created.agent_id)
        return created.agent_id

    async def propose(self, request: ProposeRequest, team_id: str = "team-a") -> Proposal:
        proposal: Final = await self.engine.propose(UserAPIKeyAuth(user_id="ana", team_id=team_id), request, BASE_URL)
        assert isinstance(proposal, Proposal), proposal
        if request.resource_id is None:
            self.track_agent(proposal.resource_id)
        return proposal

    async def propose_create(self, team_id: str, name: str | None = None) -> Proposal:
        change: Final = {"agent_name": name or f"cr-deploy-{uuid.uuid4().hex}", "agent_card_params": CARD}
        return await self.propose(ProposeRequest(resource_type="agent", change=change), team_id)

    async def propose_rename(self, agent_id: str, name: str) -> Proposal:
        return await self.propose(
            ProposeRequest(resource_type="agent", resource_id=agent_id, change={"agent_name": name})
        )

    async def deploy(self, proposal: Proposal, caller: UserAPIKeyAuth = ADMIN) -> Proposal | Refusal:
        return await self.engine.deploy(caller, proposal.id, BASE_URL)

    async def deployed(self, proposal: Proposal) -> Proposal:
        result: Final = await self.deploy(proposal)
        assert isinstance(result, Proposal), result
        return result


@asynccontextmanager
async def isolated_world(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[World]:
    monkeypatch.setattr(global_agent_registry, "agent_list", [])
    monkeypatch.setattr(global_agent_registry, "db_agent_names", frozenset())

    async def members_of(team_id: str) -> LiteLLM_TeamTable | None:
        return LiteLLM_TeamTable(team_id=team_id, members_with_roles=[Member(**member) for member in MEMBERS])

    async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
        monkeypatch.setattr(proxy_server, "prisma_client", client)
        engine: Final = ChangeRequests(client, {"agent": AgentResource(client)}, members_of)
        with ExitStack() as cleanup:
            yield World(engine, client, cleanup)


def agent_rows(agent_id: str) -> Sequence[Mapping[str, object]]:
    return read_rows(
        'SELECT agent_name, version, tpm_limit, kill_switch, access_group_ids FROM "LiteLLM_AgentsTable" '
        "WHERE agent_id = %s",
        (agent_id,),
    )


def versions_of(resource_id: str) -> Sequence[tuple[object, ...]]:
    return [
        (row["version"], row["status"], row["made_from"], row["created_by"], row["decided_by"], row["has_config"])
        for row in read_rows(
            "SELECT version, status, made_from, created_by, decided_by, config IS NOT NULL AS has_config "
            'FROM "LiteLLM_ResourceVersion" WHERE resource_id = %s ORDER BY version NULLS LAST',
            (resource_id,),
        )
    ]


def remove_team(team_id: str) -> None:
    write_rows(
        'WITH removed AS (DELETE FROM "LiteLLM_TeamTable" WHERE team_id = %s RETURNING object_permission_id) '
        'DELETE FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id IN '
        "(SELECT object_permission_id FROM removed)",
        (team_id,),
    )


def team_agents(team_id: str) -> object:
    rows: Final = read_rows(
        'SELECT p.agents FROM "LiteLLM_TeamTable" t LEFT JOIN "LiteLLM_ObjectPermissionTable" p '
        "USING (object_permission_id) WHERE t.team_id = %s",
        (team_id,),
    )
    return rows[0]["agents"]
