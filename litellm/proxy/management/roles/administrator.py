"""Only a person who is a proxy admin right now may hand out power, whatever their token was issued with."""

import os
from collections.abc import Mapping
from typing import Final

from litellm.constants import LITELLM_PROXY_ADMIN_NAME, LITELLM_PROXY_MASTER_KEY_ALIAS
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.management.roles.exceptions import only_proxy_admins
from litellm.proxy.management.roles.untyped import is_list
from litellm.repositories.role_repository import UserRow


def built_in_admin_ids() -> tuple[str, ...]:
    """The ids the master key and the environment's admin login act under. Their user row need not say admin."""
    return tuple(filter(None, (LITELLM_PROXY_ADMIN_NAME, os.getenv("PROXY_ADMIN_ID"))))


def claims_name_an_admin(claims: Mapping[str, object] | None, admin_scope: str) -> bool:
    """A JWT is checked on every request, so its admin scope is current."""
    scope: Final = (claims or {}).get("scope")
    return admin_scope in (scope.split() if isinstance(scope, str) else scope if is_list(scope) else ())


def needs_no_row(caller: UserAPIKeyAuth, admin_scope: str) -> bool:
    return caller.user_role == LitellmUserRoles.PROXY_ADMIN and (
        caller.api_key == LITELLM_PROXY_MASTER_KEY_ALIAS or claims_name_an_admin(caller.jwt_claims, admin_scope)
    )


def refuse_unless_admin_now(caller: UserAPIKeyAuth, row: UserRow | None) -> None:
    """``row`` is the caller's own user, read for this request. A cached token outlives a demotion."""
    vouched_for_now: Final = caller.authenticated_by_custom_auth or caller.via_oauth2_introspection
    without_a_row: Final = vouched_for_now or caller.user_id in built_in_admin_ids()
    is_admin: Final = without_a_row if row is None else row.user_role == LitellmUserRoles.PROXY_ADMIN.value
    if caller.user_role != LitellmUserRoles.PROXY_ADMIN or not is_admin:
        raise only_proxy_admins()
