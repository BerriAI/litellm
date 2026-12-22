from collections.abc import Iterable
from typing import Annotated, Final

from fastapi import APIRouter, Depends, Request

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.management.roles.authorize import permissions_from_roles
from litellm.proxy.management.roles.feature_flag import RolesGatedRoute
from litellm.proxy.management.roles.permissions import Permission
from litellm.proxy.management.roles.schemas import MyPermissionsResponse
from litellm.proxy.management_endpoints.management_v1.common import MANAGEMENT_V1_PREFIX

router: Final = APIRouter(prefix=MANAGEMENT_V1_PREFIX, tags=["Roles"], route_class=RolesGatedRoute)


def _names(permissions: Iterable[Permission]) -> tuple[str, ...]:
    return tuple(sorted(permission.value for permission in permissions))


@router.get("/users/me/permissions")
async def get_my_permissions(
    request: Request, caller: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]
) -> MyPermissionsResponse:
    """What the dashboard offers the signed-in user. A proxy admin holds everything."""
    is_admin: Final = caller.user_role == LitellmUserRoles.PROXY_ADMIN
    return MyPermissionsResponse(
        permissions=_names(Permission if is_admin else await permissions_from_roles(request, caller))
    )
