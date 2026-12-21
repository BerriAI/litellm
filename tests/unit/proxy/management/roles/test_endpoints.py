from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.list_api.common import ManagementProblem
from litellm.proxy.management.roles.endpoints import RoleAdministrator, create_role, router
from litellm.proxy.management.roles.permissions import Permission
from litellm.proxy.management.roles.schemas import CreateRoleRequest
from litellm.repositories.role_repository import RoleRepository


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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "permissions, status, detail",
    [
        (
            ("mcp.future.z", "mcp.server.read", "mcp.future.a"),
            400,
            "This version does not know: mcp.future.a, mcp.future.z.",
        ),
        (("mcp.server.read",), 409, "A role named 'mcp viewer' already exists."),
    ],
)
async def test_create_role_reports_unknown_permissions_before_a_duplicate_name(
    monkeypatch: pytest.MonkeyPatch, permissions: tuple[str, ...], status: int, detail: str
) -> None:
    monkeypatch.setattr(proxy_server, "premium_user", True)
    admin: Final = RoleAdministrator(UserAPIKeyAuth(user_id="admin"), RoleRepository(MagicMock()))
    request: Final = CreateRoleRequest(name="mcp viewer", permissions=frozenset(permissions))

    with pytest.raises(ManagementProblem) as error:
        await create_role(request, admin)

    problem: Final = error.value.problem
    assert (problem.status, problem.detail) == (status, detail)
