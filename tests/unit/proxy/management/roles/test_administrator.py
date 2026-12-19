import asyncio
from typing import Final

import pytest

from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_JWTAuth, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.list_api.common import ManagementProblem
from litellm.proxy.management.roles.administrator import refuse_unless_admin_now
from litellm.proxy.management.roles.endpoints import _administrator
from litellm.repositories.role_repository import UserRow

ADMIN_ROW: Final = UserRow(user_role="proxy_admin")


def _admin(*marks: str, user_id: str = "ann") -> UserAPIKeyAuth:
    caller: Final = UserAPIKeyAuth(api_key="stub", user_id=user_id, user_role=LitellmUserRoles.PROXY_ADMIN)
    for mark in marks:
        setattr(caller, mark, True)
    return caller


@pytest.mark.parametrize(
    "caller, row, allowed",
    [
        (_admin(), ADMIN_ROW, True),
        (_admin(), UserRow(user_role="internal_user"), False),
        (_admin(), None, False),
        (_admin(user_id="default_user_id"), None, True),
        (_admin("authenticated_by_custom_auth"), None, True),
        (_admin("via_oauth2_introspection"), None, True),
        (_admin("via_oauth2_introspection"), UserRow(user_role="internal_user"), False),
    ],
    ids=["admin", "demoted", "unknown", "built_in", "custom_auth", "oauth", "oauth_demoted"],
)
def test_only_someone_who_is_an_admin_now_manages_roles(
    caller: UserAPIKeyAuth, row: UserRow | None, allowed: bool
) -> None:
    if allowed:
        return refuse_unless_admin_now(caller, row)
    with pytest.raises(ManagementProblem):
        refuse_unless_admin_now(caller, row)


def test_the_admin_scope_is_the_one_sign_in_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    scope: Final = "platform:admins"
    monkeypatch.setattr(proxy_server, "litellm_jwtauth", LiteLLM_JWTAuth(admin_jwt_scope=scope))
    monkeypatch.setattr(proxy_server, "prisma_client", object())
    caller: Final = UserAPIKeyAuth(
        user_id="an-admin-without-a-row", user_role=LitellmUserRoles.PROXY_ADMIN, jwt_claims={"scope": scope}
    )
    assert asyncio.run(_administrator(caller)).caller is caller
