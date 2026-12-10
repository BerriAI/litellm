import json
from typing import Final
from unittest.mock import AsyncMock, patch

import httpx2
import pytest

from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_ObjectPermissionTable, UserAPIKeyAuth
from litellm.proxy.mcp_server import server
from tests.unit.proxy.artifacts.fakes import fake_prisma


@pytest.mark.asyncio
async def test_artifacts_connection_lists_and_calls_only_native_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "prisma_client", fake_prisma())
    monkeypatch.setattr(
        proxy_server, "general_settings", {"artifacts_enabled": True, "mcp_require_explicit_server_scope": True}
    )
    caller: Final = UserAPIKeyAuth(user_id="owner")
    auth: Final = AsyncMock(return_value=(caller, None, None, None, None, {}))
    headers: Final = {"Accept": "application/json, text/event-stream"}
    async with httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=server.app), base_url="http://gateway.example"
    ) as client:

        async def request(method: str, params: dict[str, object]) -> httpx2.Response:
            return await client.post(
                "/mcp?tools=artifacts",
                headers=headers,
                json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
            )

        with patch.object(server, "extract_mcp_auth_context", auth):
            initialized: Final = await request(
                "initialize",
                {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}},
            )
            assert initialized.json()["result"]["serverInfo"]["name"] == "litellm_artifacts"
            listed: Final = await request("tools/list", {})
            assert {t["name"] for t in listed.json()["result"]["tools"]} == {
                "litellm_publish_artifact",
                "litellm_list_artifacts",
                "litellm_delete_artifact",
            }
            refused: Final = await request("tools/call", {"name": "mcp_tool_search", "arguments": {}})
            assert "error" in refused.json()
            own: Final = await request(
                "tools/call",
                {"name": "litellm_list_artifacts", "arguments": {"litellm_tool_target": "litellm_artifacts"}},
            )
            assert json.loads(own.json()["result"]["content"][0]["text"])["artifacts"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("enabled", "caller", "servers", "status"),
    [
        (False, UserAPIKeyAuth(user_id="owner"), None, 404),
        (True, UserAPIKeyAuth(user_id="owner").model_copy(update={"mcp_toolset_id": "set"}), None, 403),
        (
            True,
            UserAPIKeyAuth(
                user_id="owner",
                object_permission=LiteLLM_ObjectPermissionTable(
                    object_permission_id="p", mcp_servers=["no-mcp-servers"]
                ),
            ),
            None,
            403,
        ),
        (True, UserAPIKeyAuth(user_id="owner"), ["another"], 403),
    ],
)
async def test_artifacts_connection_respects_feature_and_credential_scope(
    monkeypatch: pytest.MonkeyPatch, enabled: bool, caller: UserAPIKeyAuth, servers: list[str] | None, status: int
) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", {"artifacts_enabled": enabled})
    auth: Final = AsyncMock(return_value=(caller, None, servers, None, None, {}))
    with patch.object(server, "extract_mcp_auth_context", auth):
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=server.app), base_url="http://gateway.example"
        ) as client:
            response: Final = await client.post(
                "/mcp?tools=artifacts", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
            )
            assert response.status_code == status
