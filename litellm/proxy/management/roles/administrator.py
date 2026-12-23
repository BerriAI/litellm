"""Who may manage roles: a proxy admin right now, whatever their token was issued with."""

import os
from collections.abc import Mapping
from typing import Final

from litellm.constants import LITELLM_PROXY_ADMIN_NAME, LITELLM_PROXY_MASTER_KEY_ALIAS
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.db.db_lookup_gate import bounded_db_lookup
from litellm.proxy.management.roles.untyped import is_list
from litellm.repositories.role_repository import RoleRepository


def built_in_admin_ids() -> tuple[str, ...]:
    """The ids the master key and the environment's admin login act under. Their user row need not say admin."""
    return tuple(filter(None, (LITELLM_PROXY_ADMIN_NAME, os.getenv("PROXY_ADMIN_ID"))))


def _claims_name_an_admin(claims: Mapping[str, object] | None, admin_scope: str) -> bool:
    scope: Final = (claims or {}).get("scope")
    return admin_scope in (scope.split() if isinstance(scope, str) else scope if is_list(scope) else ())


async def is_proxy_admin_now(caller: UserAPIKeyAuth, admin_scope: str, store: RoleRepository) -> bool:
    if caller.user_role != LitellmUserRoles.PROXY_ADMIN:
        return False
    # These sign-ins are checked on every request, so what they say is current. Anything else may be cached.
    if (
        caller.api_key == LITELLM_PROXY_MASTER_KEY_ALIAS
        or caller.authenticated_by_custom_auth
        or _claims_name_an_admin(caller.jwt_claims, admin_scope)
    ):
        return True
    if caller.user_id is None:
        return False
    row: Final = await bounded_db_lookup(store.user_row(caller.user_id), name="role administrator")
    if row is None:
        return caller.user_id in built_in_admin_ids()
    return row.user_role == LitellmUserRoles.PROXY_ADMIN.value
