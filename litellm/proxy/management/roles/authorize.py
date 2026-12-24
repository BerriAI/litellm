"""What roles add to a caller. A role only widens today's rules, so roles that cannot be read add nothing."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from itertools import chain
from typing import Final, TypeVar

from fastapi import HTTPException, Request, status
from typing_extensions import ParamSpec

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import attribute_or_none
from litellm.models.role import HeldRole
from litellm.proxy._types import UI_TEAM_ID, LitellmUserRoles, ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.auth_utils import get_request_route
from litellm.proxy.db.db_lookup_gate import DBLookupStallTracker, bounded_db_lookup
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler
from litellm.proxy.management.roles.feature_flag import roles_enabled
from litellm.proxy.management.roles.permissions import (
    BUILT_IN_ROLES,
    Needs,
    NeedsPermissions,
    Permission,
    known_permissions,
)
from litellm.proxy.management.roles.role_reads import held_roles
from litellm.repositories.role_repository import RoleRepository

# Set on requests the gateway makes for an MCP client, which never use roles.
WITHOUT_ROLES_SCOPE_KEY: Final = "litellm_without_roles"
# A key limited to certain routes gets none of these: each would give it more on a route it can already reach.
_NOT_FOR_LIMITED_KEYS: Final = frozenset(
    {
        Permission.MCP_SERVER_READ,
        Permission.MCP_SERVER_CONNECTION_UPDATE,
        Permission.MCP_SERVER_CREATE,
        Permission.MCP_SERVER_HEALTH_RUN,
        Permission.MCP_SERVER_LIMITS_UPDATE,
        Permission.MCP_SERVER_METADATA_UPDATE,
        Permission.MCP_SUBMISSION_READ,
        Permission.MCP_AUDIT_READ,
        Permission.MCP_TOOLSET_READ,
        Permission.MCP_TOOLSET_WRITE,
        Permission.MCP_SERVER_DELETE,
        Permission.MCP_SUBMISSION_DECIDE,
        Permission.GUARDRAIL_READ,
        Permission.GUARDRAIL_TEST,
        Permission.GUARDRAIL_CREATE,
        Permission.GUARDRAIL_UPDATE,
        Permission.GUARDRAIL_DELETE,
        Permission.GUARDRAIL_APPROVE,
    }
)
# The table does not exist, or the gateway's database login was never given it.
_NOT_SET_UP: Final = frozenset({"42P01", "42501"})
# Its own tracker, so a slow role read is not counted as a stall of the reads that sign-in needs.
_STALLS: Final = DBLookupStallTracker()
# The attribute a marked endpoint carries: the permissions that open it.
_OPENED_BY: Final = "litellm_opened_by"
_OPENED_BY_ROLE: Final = "litellm_opened_by_role"


@dataclass(frozen=True, slots=True)
class _Opens:
    permissions: frozenset[Permission]


_Endpoint = TypeVar("_Endpoint", bound=Callable[..., object])
_RuleArguments = ParamSpec("_RuleArguments")


@cache
def _warn_not_set_up() -> None:
    """Once per process, because every request of every user can reach this."""
    verbose_proxy_logger.warning(
        "Roles add nothing: the role tables are missing, or this database login may not read them. "
        "Run the database migrations and grant the login access to use roles."
    )


def _granted(role: HeldRole) -> frozenset[Permission]:
    built_in: Final = BUILT_IN_ROLES.get(role.role_id)
    return built_in.permissions if built_in is not None else known_permissions(role.permissions or ())


def _is_the_person(caller: UserAPIKeyAuth) -> bool:
    """Someone who signed in, or whom an admin's key acts for. No other virtual key carries a person's roles."""
    if caller.agent_id is not None:
        return False
    signed_in: Final = caller.is_session_token or caller.via_oauth2_introspection or caller.team_id == UI_TEAM_ID
    if signed_in or caller.impersonated_by is not None:
        return True
    return caller.token is None and caller.jwt_claims is not None


async def permissions_from_roles(request: Request, caller: UserAPIKeyAuth) -> frozenset[Permission]:
    """What the caller's roles grant them, read now from the primary. A read that fails grants nothing."""
    from litellm.proxy.proxy_server import prisma_client

    if not roles_enabled() or prisma_client is None:
        return frozenset()
    if caller.user_id is None or request.scope.get(WITHOUT_ROLES_SCOPE_KEY) or not _is_the_person(caller):
        return frozenset()
    try:
        roles: Final = await bounded_db_lookup(
            held_roles(RoleRepository(prisma_client), caller.user_id), name="role", tracker=_STALLS
        )
    except Exception as exc:  # noqa: BLE001  # whatever fails, a role must not change today's answer
        if PrismaDBExceptionHandler.postgres_sqlstate(exc) in _NOT_SET_UP:
            _warn_not_set_up()
        else:
            verbose_proxy_logger.warning(
                "Could not read the caller's roles (%s), so they add nothing to this request", type(exc).__name__
            )
        return frozenset()
    granted: Final = frozenset(chain.from_iterable(map(_granted, roles)))
    return granted - _NOT_FOR_LIMITED_KEYS if attribute_or_none(caller, "allowed_routes") else granted


def role_route(*permissions: Permission) -> Callable[[_Endpoint], _Endpoint]:
    """Any one of these permissions opens this endpoint. Auth reads roles only on endpoints marked like this."""

    def mark(endpoint: _Endpoint) -> _Endpoint:
        setattr(endpoint, _OPENED_BY, _Opens(frozenset(permissions)))
        return endpoint

    return mark


def _opened_by(request: Request) -> frozenset[Permission]:
    marked: Final[object] = getattr(request.scope.get("endpoint"), _OPENED_BY, None)
    return marked.permissions if isinstance(marked, _Opens) else frozenset[Permission]()


def _kept_for_proxy_admins(route: str) -> bool:
    """Whether ``admin_only_routes`` lists the route, which no role overrides."""
    from litellm.proxy.auth.route_checks import RouteChecks

    try:
        RouteChecks.custom_admin_only_route_check(route)
    except HTTPException:
        return True
    return False


async def with_role_permissions(request: Request, caller: UserAPIKeyAuth) -> UserAPIKeyAuth:
    """``caller`` carrying what its roles grant on this endpoint, and nothing left from an earlier request.

    The same object when nothing changes. Otherwise a copy, because ``caller`` may be the cached key other requests share.
    """
    reads: Final = (
        bool(_opened_by(request))
        and caller.user_role != LitellmUserRoles.PROXY_ADMIN
        and not _kept_for_proxy_admins(get_request_route(request))
    )
    granted: Final = await permissions_from_roles(request, caller) if reads else frozenset[Permission]()
    return caller if granted == caller.role_permissions else caller.with_role_permissions(granted)


def widened_by_roles(
    rule: Callable[_RuleArguments, object], request: Request, caller: UserAPIKeyAuth | None
) -> Callable[_RuleArguments, object]:
    """``rule`` itself, unless a role the caller holds opens this endpoint. Then ``rule`` decides first and the role second."""
    if caller is None or not caller.role_permissions or caller.role_permissions.isdisjoint(_opened_by(request)):
        return rule

    def rule_then_role(
        *args: _RuleArguments.args,
        **kwargs: _RuleArguments.kwargs,  # kwargs-ok: the wrapped rule's own parameters, typed by ParamSpec
    ) -> object:
        try:
            return rule(*args, **kwargs)
        except (HTTPException, ProxyException):
            request.scope[_OPENED_BY_ROLE] = True
            return True

    return rule_then_role


def held(caller: UserAPIKeyAuth) -> frozenset[Permission]:
    """Only what roles gave the caller on this endpoint. Empty for a proxy admin, whose power is not from a role."""
    return known_permissions(caller.role_permissions)


def opened_by_role(request: Request) -> bool:
    """Whether today's rules refused this request and a role let it in."""
    return request.scope.get(_OPENED_BY_ROLE) is True


def may(caller: UserAPIKeyAuth, permission: Permission) -> bool:
    """Whether the caller is a proxy admin, or holds the permission through a role on this endpoint."""
    return caller.user_role == LitellmUserRoles.PROXY_ADMIN or permission in caller.role_permissions


def require(caller: UserAPIKeyAuth, needs: Needs) -> None:
    """403 unless the caller is a proxy admin, or holds through roles everything ``needs`` names."""
    if caller.user_role == LitellmUserRoles.PROXY_ADMIN:
        return
    if isinstance(needs, NeedsPermissions):
        missing: Final = needs.permissions - held(caller)
        if not missing:
            return
        names: Final = ", ".join(sorted(permission.value for permission in missing))
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"error": f"Your roles do not include this. Missing: {names}"},
        )
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail={"error": "Only a proxy admin can do this. No role includes it."},
    )
