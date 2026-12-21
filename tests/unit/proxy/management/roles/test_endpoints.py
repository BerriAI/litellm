from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.management.roles.endpoints import router
from litellm.proxy.management.roles.permissions import Permission


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role, assignments, expected",
    [
        (LitellmUserRoles.INTERNAL_USER, [], []),
        (
            LitellmUserRoles.INTERNAL_USER,
            [{"role_id": "viewer", "permissions": ["mcp.server.read", "mcp.future"]}],
            ["mcp.server.read"],
        ),
        (LitellmUserRoles.PROXY_ADMIN, [], sorted(permission.value for permission in Permission)),
    ],
    ids=["no_roles", "known_permissions_only", "proxy_admin"],
)
async def test_my_permissions_reports_the_callers_effective_permissions(
    monkeypatch: pytest.MonkeyPatch, role: LitellmUserRoles, assignments: list[dict[str, object]], expected: list[str]
) -> None:
    db: Final = MagicMock()
    db.writer_db.query_raw = AsyncMock(return_value=assignments)
    monkeypatch.setattr(proxy_server, "prisma_client", db)
    app: Final = FastAPI()
    app.include_router(router)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_id="member", user_role=role)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="https://proxy.example.com") as client:
        response: Final = await client.get("/management/v1/users/me/permissions")

    assert response.status_code == 200, response.text
    assert response.json() == {"permissions": expected}
