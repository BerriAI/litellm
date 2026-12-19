from collections.abc import Awaitable, Iterable
from dataclasses import dataclass
from typing import Annotated, Final, TypeAlias, TypeVar

from fastapi import APIRouter, Depends

from litellm._logging import verbose_proxy_logger
from litellm.constants import LITELLM_PROXY_ADMIN_NAME
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.db.db_lookup_gate import bounded_db_lookup
from litellm.proxy.management.roles.administrator import needs_no_row, refuse_unless_admin_now
from litellm.proxy.management.roles.dependency import RolesOfCaller
from litellm.proxy.management.roles.exceptions import (
    no_database,
    only_proxy_admins,
    roles_unavailable,
)
from litellm.proxy.management.roles.permissions import (
    BUILT_IN_ROLES,
    BuiltInRole,
    Permission,
)
from litellm.proxy.management.roles.schemas import (
    MyPermissionsResponse,
    RoleResponse,
    RolesResponse,
)
from litellm.proxy.management_endpoints.management_v1.common import MANAGEMENT_V1_PREFIX
from litellm.repositories.role_repository import RoleRepository

router: Final = APIRouter(prefix=MANAGEMENT_V1_PREFIX, tags=["Roles"])
_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class RoleAdministrator:
    caller: UserAPIKeyAuth
    store: RoleRepository

    @property
    def name(self) -> str:
        return self.caller.user_id or LITELLM_PROXY_ADMIN_NAME


async def _stored(work: Awaitable[_T]) -> _T:
    try:
        return await work
    except Exception as exc:
        verbose_proxy_logger.exception("Could not reach the stored roles")
        raise roles_unavailable() from exc


async def _administrator(caller: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]) -> RoleAdministrator:
    from litellm.proxy.proxy_server import litellm_jwtauth, prisma_client

    if caller.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise only_proxy_admins()
    if prisma_client is None:
        raise no_database()
    store: Final = RoleRepository(prisma_client)
    if not needs_no_row(caller, litellm_jwtauth.admin_jwt_scope):
        row: Final = (
            await _stored(bounded_db_lookup(store.user_row(caller.user_id), name="role administrator"))
            if caller.user_id is not None
            else None
        )
        refuse_unless_admin_now(caller, row)
    return RoleAdministrator(caller, store)


Administrator: TypeAlias = Annotated[RoleAdministrator, Depends(_administrator)]


def _names(permissions: Iterable[Permission]) -> tuple[str, ...]:
    return tuple(sorted(permission.value for permission in permissions))


def _built_in_response(role: BuiltInRole) -> RoleResponse:
    return RoleResponse(
        role_id=role.role_id,
        name=role.name,
        description=role.description,
        permissions=_names(role.permissions),
        built_in=True,
    )


@router.get("/roles")
async def list_roles(admin: Administrator) -> RolesResponse:
    """List the built-in roles, the custom roles and every permission a role can contain. Proxy admins only."""
    return RolesResponse(
        roles=tuple(map(_built_in_response, BUILT_IN_ROLES.values())),
    )


@router.get("/users/me/permissions")
async def get_my_permissions(
    caller: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)], roles: RolesOfCaller
) -> MyPermissionsResponse:
    """What the dashboard offers the signed-in user. A proxy admin holds everything."""
    is_admin: Final = caller.user_role == LitellmUserRoles.PROXY_ADMIN
    return MyPermissionsResponse(permissions=_names(Permission if is_admin else await roles.held()))
