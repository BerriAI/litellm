import json
from collections.abc import Awaitable, Iterable
from dataclasses import dataclass
from typing import Annotated, Final, TypeAlias, TypeVar

from fastapi import APIRouter, Depends, Path, Request, Response, status

from litellm._logging import verbose_proxy_logger
from litellm.constants import LITELLM_PROXY_ADMIN_NAME
from litellm.models.role import RoleAssignment
from litellm.proxy._types import AUDIT_ACTIONS, LitellmTableNames, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.management.roles.administrator import built_in_admin_ids, is_proxy_admin_now
from litellm.proxy.management.roles.authorize import permissions_from_roles
from litellm.proxy.management.roles.exceptions import (
    license_needed,
    no_database,
    only_proxy_admins,
    role_not_found,
    roles_unavailable,
    user_not_found,
)
from litellm.proxy.management.roles.feature_flag import RolesGatedRoute
from litellm.proxy.management.roles.permissions import (
    BUILT_IN_ROLES,
    PERMISSIONS,
    BuiltInRole,
    Permission,
)
from litellm.proxy.management.roles.schemas import (
    STORABLE,
    AssignedRoleResponse,
    AssignedRolesResponse,
    MyPermissionsResponse,
    PermissionResponse,
    RoleResponse,
    RolesResponse,
)
from litellm.proxy.management_endpoints.management_v1.common import MANAGEMENT_V1_PREFIX
from litellm.proxy.management_helpers.audit_logs import create_object_audit_log
from litellm.repositories.role_repository import AssignOutcome, RoleRepository

router: Final = APIRouter(prefix=MANAGEMENT_V1_PREFIX, tags=["Roles"], route_class=RolesGatedRoute)
_T = TypeVar("_T")
StoredId: TypeAlias = Annotated[str, Path(pattern=STORABLE)]


@dataclass(frozen=True, slots=True)
class RoleAdministrator:
    caller: UserAPIKeyAuth
    store: RoleRepository

    @property
    def name(self) -> str:
        return self.caller.user_id or LITELLM_PROXY_ADMIN_NAME


async def _or_unavailable(work: Awaitable[_T]) -> _T:
    try:
        return await work
    except Exception as exc:
        verbose_proxy_logger.exception("Could not reach the stored roles")
        raise roles_unavailable() from exc


async def _administrator(caller: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]) -> RoleAdministrator:
    from litellm.proxy.proxy_server import litellm_jwtauth, prisma_client

    if prisma_client is None:
        raise no_database()
    store: Final = RoleRepository(prisma_client)
    if not await _or_unavailable(is_proxy_admin_now(caller, litellm_jwtauth.admin_jwt_scope, store)):
        raise only_proxy_admins()
    return RoleAdministrator(caller, store)


Administrator: TypeAlias = Annotated[RoleAdministrator, Depends(_administrator)]


def _require_license() -> None:
    from litellm.proxy.proxy_server import premium_user

    if premium_user is not True:
        raise license_needed()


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


async def _audit(admin: RoleAdministrator, action: AUDIT_ACTIONS, subject: RoleAssignment) -> None:
    value: Final = json.dumps(subject.model_dump(mode="json"))
    await create_object_audit_log(
        object_id=subject.user_id,
        action=action,
        litellm_changed_by=None,
        user_api_key_dict=admin.caller,
        litellm_proxy_admin_name=LITELLM_PROXY_ADMIN_NAME,
        table_name=LitellmTableNames.ROLE_ASSIGNMENT_TABLE_NAME,
        before_value=value if action == "deleted" else None,
        after_value=None if action == "deleted" else value,
    )


@router.get("/roles")
async def list_roles(admin: Administrator) -> RolesResponse:
    """List the built-in roles and every permission a role can contain. Proxy admins only."""
    return RolesResponse(
        roles=tuple(map(_built_in_response, BUILT_IN_ROLES.values())),
        permissions=tuple(
            PermissionResponse(name=permission.value, description=info.description, trusted=info.trusted)
            for permission, info in PERMISSIONS.items()
        ),
    )


@router.get("/users/me/permissions")
async def get_my_permissions(
    request: Request, caller: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]
) -> MyPermissionsResponse:
    """What the dashboard offers the signed-in user. A proxy admin holds everything."""
    is_admin: Final = caller.user_role == LitellmUserRoles.PROXY_ADMIN
    return MyPermissionsResponse(
        permissions=_names(Permission if is_admin else await permissions_from_roles(request, caller))
    )


@router.get("/users/{user_id:path}/roles")
async def list_user_roles(user_id: StoredId, admin: Administrator) -> AssignedRolesResponse:
    """List the roles a user holds and who gave them. Proxy admins only."""
    assignments: Final = await _or_unavailable(admin.store.assignments(user_id))
    names: Final = {role.role_id: role.name for role in BUILT_IN_ROLES.values()}
    return AssignedRolesResponse(
        roles=tuple(
            AssignedRoleResponse(
                role_id=held.role_id,
                name=names.get(held.role_id),
                known=held.role_id in names,
                assigned_by=held.assigned_by,
                created_at=held.created_at,
            )
            for held in assignments
        )
    )


@router.put("/users/{user_id:path}/roles/{role_id}", status_code=status.HTTP_204_NO_CONTENT)
async def assign_role(user_id: StoredId, role_id: StoredId, admin: Administrator) -> Response:
    """Give a user a role. Proxy admins only, and it needs an enterprise license."""
    _require_license()
    if role_id not in BUILT_IN_ROLES:
        raise role_not_found(role_id)
    outcome: Final = await _or_unavailable(
        admin.store.assign_built_in(user_id, role_id, admin.name, built_in_admin_ids())
    )
    if outcome == AssignOutcome.USER_NOT_FOUND:
        raise user_not_found(user_id)
    if isinstance(outcome, RoleAssignment):
        await _audit(admin, "created", outcome)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete("/users/{user_id:path}/roles/{role_id}", status_code=status.HTTP_204_NO_CONTENT)
async def unassign_role(user_id: StoredId, role_id: StoredId, admin: Administrator) -> Response:
    """Works without a license and for a role this version does not know, so power can always be taken away."""
    removed: Final = await _or_unavailable(admin.store.unassign(user_id, role_id))
    if removed is not None:
        await _audit(admin, "deleted", removed)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
