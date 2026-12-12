import json
import os
import uuid
from typing import Final

import httpx
import pytest
from fastapi import FastAPI
from integration._support.database import write_rows

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, ProxyException, UserAPIKeyAuth
from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.change_requests.routes import router
from litellm.repositories.database import Database
from tests.integration._support.prisma_clients import connected_proxy_prisma

CARD: Final = {"name": "Agent", "url": "https://93.184.215.14/a2a", "protocolVersion": "1.0"}


def _app(caller: UserAPIKeyAuth) -> FastAPI:
    app: Final = FastAPI()
    app.include_router(router)
    app.add_exception_handler(ProxyException, proxy_server.openai_exception_handler)
    app.dependency_overrides[user_api_key_auth] = lambda: caller
    return app


@pytest.mark.asyncio
async def test_each_route_answers_with_the_engines_result_or_its_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    team: Final = f"cr-routes-{uuid.uuid4().hex}"
    members: Final = [{"user_id": "ana", "role": "user"}]
    ana: Final = UserAPIKeyAuth(user_id="ana", team_id=team, user_role=LitellmUserRoles.INTERNAL_USER)
    admin: Final = UserAPIKeyAuth(user_id="root", user_role=LitellmUserRoles.PROXY_ADMIN)
    change: Final = {"agent_name": f"cr-routes-{uuid.uuid4().hex}", "agent_card_params": CARD}
    monkeypatch.setattr(proxy_server, "general_settings", {"enable_change_requests": True})
    monkeypatch.setattr(global_agent_registry, "agent_list", [])
    try:
        async with connected_proxy_prisma(os.environ["DATABASE_URL"]) as client:
            database: Final = await Database.open(
                client, os.environ["DATABASE_URL"], None, writer_connections=2, reader_connections=0
            )
            try:
                monkeypatch.setattr(proxy_server, "prisma_client", client)
                await client.db.litellm_teamtable.create(
                    data={"team_id": team, "members_with_roles": json.dumps(members)}
                )
                as_ana: Final = httpx.AsyncClient(transport=httpx.ASGITransport(app=_app(ana)), base_url="http://gw")
                as_admin: Final = httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=_app(admin)), base_url="http://gw"
                )
                async with as_ana, as_admin:
                    first: Final = await as_ana.post(
                        "/v1/change_requests", json={"resource_type": "agent", "change": change}
                    )
                    second: Final = await as_ana.post(
                        "/v1/change_requests", json={"resource_type": "agent", "change": change}
                    )
                    read: Final = await as_ana.get(f"/v1/change_requests/{first.json()['id']}")
                    withdrawn: Final = await as_ana.post(f"/v1/change_requests/{first.json()['id']}/withdraw")
                    rejected: Final = await as_admin.post(
                        f"/v1/change_requests/{second.json()['id']}/decide", json={"deploy": False, "note": "not now"}
                    )
                    decided_twice: Final = await as_admin.post(
                        f"/v1/change_requests/{second.json()['id']}/decide", json={"deploy": False}
                    )
                    third: Final = await as_ana.post(
                        "/v1/change_requests", json={"resource_type": "agent", "change": change}
                    )
                    deployed: Final = await as_admin.post(
                        f"/v1/change_requests/{third.json()['id']}/decide", json={"deploy": True}
                    )
                    deployed_twice: Final = await as_admin.post(
                        f"/v1/change_requests/{third.json()['id']}/decide", json={"deploy": True}
                    )
                    listed: Final = await as_ana.get("/v1/change_requests", params={"status": "withdrawn"})
                    missing: Final = await as_ana.get(f"/v1/change_requests/{uuid.uuid4()}")
            finally:
                await database.aclose()
    finally:
        write_rows(
            'DELETE FROM "LiteLLM_ResourceVersion" WHERE resource_id IN '
            '(SELECT agent_id FROM "LiteLLM_AgentsTable" WHERE agent_name = %s)',
            (change["agent_name"],),
        )
        write_rows('DELETE FROM "LiteLLM_AgentsTable" WHERE agent_name = %s', (change["agent_name"],))
        write_rows('DELETE FROM "LiteLLM_ResourceVersion" WHERE team_id = %s', (team,))
        write_rows('DELETE FROM "LiteLLM_TeamTable" WHERE team_id = %s', (team,))

    assert (first.status_code, first.json()["status"], first.json()["created_by"]) == (200, "proposed", "ana")
    assert (read.status_code, read.json()) == (200, first.json())
    assert listed.status_code == 200
    assert [proposal["id"] for proposal in listed.json() if proposal["team_id"] == team] == [first.json()["id"]]
    assert (withdrawn.status_code, withdrawn.json()["status"]) == (200, "withdrawn")
    assert (rejected.status_code, rejected.json()["status"], rejected.json()["note"]) == (200, "rejected", "not now")
    assert decided_twice.status_code == 409
    assert (deployed.status_code, deployed.json()["status"], deployed.json()["version"]) == (200, "deployed", 1)
    assert deployed_twice.status_code == 409
    assert missing.status_code == 404
