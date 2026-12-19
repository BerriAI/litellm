import asyncio
from typing import Final

import pytest

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.management.roles.authorize import CallerRoles
from litellm.proxy.management.roles.endpoints import get_my_permissions
from litellm.proxy.management.roles.permissions import Permission


class _Database:
    """One person holds the built-in viewer role, and nobody else holds any."""

    @property
    def writer_db(self) -> "_Database":
        return self

    async def query_raw(self, query: str, user_id: str) -> list[dict[str, object]]:
        return [{"role_id": "mcp-viewer", "permissions": None}] if user_id == "viewer" else []


@pytest.mark.parametrize(
    "user_id, user_role, shown",
    [
        ("nobody", LitellmUserRoles.INTERNAL_USER, ()),
        ("viewer", LitellmUserRoles.INTERNAL_USER, ("mcp.server.read",)),
        ("viewer", LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, ("mcp.server.read",)),
        ("admin", LitellmUserRoles.PROXY_ADMIN, tuple(sorted(permission.value for permission in Permission))),
    ],
    ids=["no_role", "role", "admin_viewer_with_a_role", "proxy_admin"],
)
def test_a_person_is_told_exactly_what_their_roles_allow(
    user_id: str, user_role: LitellmUserRoles, shown: tuple[str, ...]
) -> None:
    caller: Final = UserAPIKeyAuth(user_id=user_id, user_role=user_role)
    answer: Final = asyncio.run(get_my_permissions(caller, CallerRoles(user_id, _Database())))
    assert answer.permissions == shown
