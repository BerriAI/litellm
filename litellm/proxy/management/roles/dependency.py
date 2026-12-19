from typing import Annotated, Final, TypeAlias

from fastapi import Depends, Request

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.management.roles.authorize import CallerRoles, roles_of

# Holds nothing and never reads: a proxy admin needs no role, and a handler called from Python has no request.
NO_ROLES: Final = CallerRoles()


async def _caller_roles(request: Request, caller: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]) -> CallerRoles:
    return NO_ROLES if caller.user_role == LitellmUserRoles.PROXY_ADMIN else roles_of(request, caller)


RolesOfCaller: TypeAlias = Annotated[CallerRoles, Depends(_caller_roles)]
