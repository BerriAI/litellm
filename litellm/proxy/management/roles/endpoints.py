import json
from collections.abc import Awaitable, Iterable
from dataclasses import dataclass
from typing import Annotated, Final, TypeAlias, TypeVar

from fastapi import APIRouter, Depends, Path, Request, Response, status

from litellm._logging import verbose_proxy_logger
from litellm.constants import LITELLM_PROXY_ADMIN_NAME
from litellm.models.role import RoleAssignment, StoredRole
from litellm.proxy._types import AUDIT_ACTIONS, LitellmTableNames, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.management.roles.administrator import built_in_admin_ids, is_proxy_admin_now
from litellm.proxy.management.roles.authorize import permissions_from_roles
from litellm.proxy.management.roles.exceptions import (
    built_in_role,
    license_needed,
    name_taken,
    no_database,
    only_proxy_admins,
    refused,
    role_not_found,
    roles_unavailable,
    unknown_permissions,
    user_not_found,
)
from litellm.proxy.management.roles.feature_flag import RolesGatedRoute
from litellm.proxy.management.roles.permissions import (
    BUILT_IN_ROLES,
    PERMISSIONS,
    BuiltInRole,
    Permission,
    known_permissions,
)
from litellm.proxy.management.roles.schemas import (
    STORABLE,
    AssignedRoleResponse,
    AssignedRolesResponse,
    CreateRoleRequest,
    MyPermissionsResponse,
    PermissionResponse,
    RoleResponse,
    RolesResponse,
    UpdateRoleRequest,
)
from litellm.proxy.management_endpoints.management_v1.common import MANAGEMENT_V1_PREFIX
from litellm.proxy.management_helpers.audit_logs import create_object_audit_log
from litellm.repositories.role_repository import AssignOutcome, RoleRepository, RoleWriteRefusal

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


def _refuse_unknown(names: frozenset[str], already_stored: Iterable[str] = ()) -> None:
    unknown: Final = names - {permission.value for permission in known_permissions(names)} - frozenset(already_stored)
    if unknown:
        raise unknown_permissions(unknown)


def _refuse_built_in_name(name: str) -> None:
    if name.casefold() in {role.name.casefold() for role in BUILT_IN_ROLES.values()}:
        raise name_taken(name)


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


def _stored_response(role: StoredRole) -> RoleResponse:
    known: Final = _names(known_permissions(role.permissions))
    return RoleResponse(
        role_id=role.role_id,
        name=role.name,
        description=role.description,
        permissions=known,
        unknown_permissions=tuple(sorted(frozenset(role.permissions) - frozenset(known))),
        built_in=False,
        version=role.version,
    )


async def _audit(
    admin: RoleAdministrator,
    action: AUDIT_ACTIONS,
    subject: StoredRole | RoleAssignment,
    *,
    replaced: StoredRole | None = None,
) -> None:
    before: Final = subject if action == "deleted" else replaced
    after: Final = None if action == "deleted" else subject
    await create_object_audit_log(
        object_id=subject.role_id if isinstance(subject, StoredRole) else subject.user_id,
        action=action,
        litellm_changed_by=None,
        user_api_key_dict=admin.caller,
        litellm_proxy_admin_name=LITELLM_PROXY_ADMIN_NAME,
        table_name=LitellmTableNames.ROLE_TABLE_NAME
        if isinstance(subject, StoredRole)
        else LitellmTableNames.ROLE_ASSIGNMENT_TABLE_NAME,
        before_value=json.dumps(before.model_dump(mode="json")) if before else None,
        after_value=json.dumps(after.model_dump(mode="json")) if after else None,
    )


@router.get("/roles")
async def list_roles(admin: Administrator) -> RolesResponse:
    """List the built-in roles, the custom roles and every permission a role can contain. Proxy admins only."""
    stored: Final = await _or_unavailable(admin.store.list_roles())
    return RolesResponse(
        roles=(*map(_built_in_response, BUILT_IN_ROLES.values()), *map(_stored_response, stored)),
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


@router.post("/roles", status_code=status.HTTP_201_CREATED)
async def create_role(body: CreateRoleRequest, admin: Administrator) -> RoleResponse:
    """Create a custom role from a list of permissions. Proxy admins only, and it needs an enterprise license."""
    _require_license()
    _refuse_unknown(body.permissions)
    _refuse_built_in_name(body.name)
    created: Final = await _or_unavailable(
        admin.store.create(body.name, body.description, sorted(body.permissions), admin.name)
    )
    if created is RoleWriteRefusal.NAME_TAKEN:
        raise name_taken(body.name)
    await _audit(admin, "created", created)
    return _stored_response(created)


@router.put("/roles/{role_id}")
async def update_role(role_id: StoredId, body: UpdateRoleRequest, admin: Administrator) -> RoleResponse:
    """Replace a custom role's name, description and permissions. Refused if it changed since `version`."""
    if role_id in BUILT_IN_ROLES:
        raise built_in_role(role_id)
    stored: Final = await _or_unavailable(admin.store.get(role_id))
    if stored is None:
        raise role_not_found(role_id)
    # The license and the unknown names are judged against the very version the write replaces.
    if stored.version != body.version:
        raise refused(RoleWriteRefusal.STALE_VERSION, role_id)
    if not body.permissions <= frozenset(stored.permissions):
        _require_license()
    _refuse_unknown(body.permissions, already_stored=stored.permissions)
    _refuse_built_in_name(body.name)
    updated: Final = await _or_unavailable(
        admin.store.update(role_id, body.version, body.name, body.description, sorted(body.permissions), admin.name)
    )
    if isinstance(updated, RoleWriteRefusal):
        raise refused(updated, role_id, body.name)
    await _audit(admin, "updated", updated, replaced=stored)
    return _stored_response(updated)


@router.delete("/roles/{role_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_role(role_id: StoredId, admin: Administrator) -> Response:
    """Delete a custom role that nobody holds. Proxy admins only."""
    if role_id in BUILT_IN_ROLES:
        raise built_in_role(role_id)
    deleted: Final = await _or_unavailable(admin.store.delete(role_id))
    if isinstance(deleted, RoleWriteRefusal):
        raise refused(deleted, role_id)
    await _audit(admin, "deleted", deleted)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/users/{user_id:path}/roles")
async def list_user_roles(user_id: StoredId, admin: Administrator) -> AssignedRolesResponse:
    """List the roles a user holds and who gave them. Proxy admins only."""
    assignments: Final = await _or_unavailable(admin.store.assignments(user_id))
    names: Final = {
        **{
            role.role_id: role.name for role in (await _or_unavailable(admin.store.list_roles()) if assignments else ())
        },
        **{role.role_id: role.name for role in BUILT_IN_ROLES.values()},
    }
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
    give: Final = admin.store.assign_built_in if role_id in BUILT_IN_ROLES else admin.store.assign_custom
    outcome: Final = await _or_unavailable(give(user_id, role_id, admin.name, built_in_admin_ids()))
    if outcome == AssignOutcome.ROLE_NOT_FOUND:
        raise role_not_found(role_id)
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
