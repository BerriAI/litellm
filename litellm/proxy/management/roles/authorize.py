"""What roles add to a caller. A role only widens today's rules, and roles that cannot be read are never "none"."""

from collections.abc import MutableMapping
from dataclasses import dataclass, field
from functools import cache
from itertools import chain
from typing import TYPE_CHECKING, Final, TypeAlias

from fastapi import HTTPException, Request, status

from litellm._logging import verbose_proxy_logger
from litellm.models.role import HeldRole
from litellm.proxy._types import UI_TEAM_ID, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.db.db_lookup_gate import bounded_db_lookup
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler
from litellm.proxy.management.roles.permissions import BUILT_IN_ROLES, Permission, known_permissions
from litellm.repositories.role_repository import RoleRepository

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

# Set on requests the gateway makes for an MCP client, which never use roles.
WITHOUT_ROLES_SCOPE_KEY: Final = "litellm_without_roles"
# The table does not exist, or the gateway's database login was never given it.
_NOT_SET_UP: Final = frozenset({"42P01", "42501"})
_ADMIN_ONLY: Final = "Only a proxy admin can do this. No role includes it."
_UNREADABLE: Final = "LiteLLM could not read your roles, so this request was not processed. Try again."


@dataclass(frozen=True, slots=True)
class NeedsPermissions:
    """The caller needs every one of these. Naming none is a caller bug, because nothing would be checked."""

    permissions: frozenset[Permission]

    def __post_init__(self) -> None:
        if not self.permissions:
            raise ValueError("name at least one permission, or use NeedsProxyAdmin")


@dataclass(frozen=True, slots=True)
class NeedsProxyAdmin:
    pass


Needs: TypeAlias = NeedsPermissions | NeedsProxyAdmin


@cache
def _warn_not_set_up() -> None:
    """Once per process, because every management request of every user reaches this."""
    verbose_proxy_logger.warning(
        "Roles are off: the role tables are missing, or this database login may not read them. "
        "Run the database migrations and grant the login access to use roles."
    )


def _granted(role: HeldRole) -> frozenset[Permission]:
    built_in: Final = BUILT_IN_ROLES.get(role.role_id)
    return built_in.permissions if built_in is not None else known_permissions(role.permissions or ())


@dataclass(frozen=True, slots=True)
class _Reads:
    by_user: MutableMapping[str, frozenset[Permission]] = field(  # mutable-ok: filled by the first read
        default_factory=dict[str, frozenset[Permission]]
    )


@dataclass(frozen=True, slots=True)
class CallerRoles:
    user_id: str | None = None
    prisma_client: "PrismaClient | None" = None
    _reads: _Reads = field(default_factory=_Reads)
    opened_route: bool = False
    """True when today's rules refused this route and a role opened it, so the caller sees only what roles show."""

    async def held(self) -> frozenset[Permission]:
        if self.user_id is None or self.prisma_client is None:
            return frozenset()
        read: Final = self._reads.by_user
        if self.user_id not in read:
            read[self.user_id] = await self._stored(self.user_id, self.prisma_client)
        return read[self.user_id]

    async def holds(self, permission: Permission) -> bool:
        return permission in await self.held()

    @staticmethod
    async def _stored(user_id: str, prisma_client: "PrismaClient") -> frozenset[Permission]:
        try:
            roles: Final = await bounded_db_lookup(RoleRepository(prisma_client).held_roles(user_id), name="role")
        except Exception as exc:
            if PrismaDBExceptionHandler.postgres_sqlstate(exc) in _NOT_SET_UP:
                _warn_not_set_up()
                return frozenset()
            verbose_proxy_logger.exception("Could not read the caller's roles")
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail={"error": _UNREADABLE}) from exc
        return frozenset(chain.from_iterable(_granted(role) for role in roles))


def _is_team_key(caller: UserAPIKeyAuth) -> bool:
    """A team's admins can create and reissue its keys, whoever the key names, so the key is not that person."""
    is_key: Final = caller.token is not None and not caller.via_oauth2_introspection
    return is_key and caller.team_id not in (None, UI_TEAM_ID)


def roles_of(request: Request, caller: UserAPIKeyAuth) -> CallerRoles:
    """One answer per request and user: an impersonated request must not reuse the first caller's."""
    from litellm.proxy.proxy_server import prisma_client

    if request.scope.get(WITHOUT_ROLES_SCOPE_KEY) or _is_team_key(caller):
        return CallerRoles()
    found: Final[object] = getattr(request.state, "role_permissions", None)
    shared: Final = found if isinstance(found, _Reads) else _Reads()
    request.state.role_permissions = shared  # rebind-ok: the route gate and the handler share one read
    return CallerRoles(
        user_id=caller.user_id,
        prisma_client=prisma_client,
        _reads=shared,
        opened_route=getattr(request.state, "opened_by_role", False) is True,
    )


async def require(caller: UserAPIKeyAuth, roles: CallerRoles, needs: Needs, refusal: HTTPException) -> None:
    """Raise unless the caller is a proxy admin or holds everything needed. A caller with no role gets ``refusal``."""
    if caller.user_role == LitellmUserRoles.PROXY_ADMIN:
        return
    held: Final = await roles.held()
    if not held:
        raise refusal
    if isinstance(needs, NeedsProxyAdmin):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail={"error": _ADMIN_ONLY})
    missing: Final = needs.permissions - held
    if not missing:
        return
    names: Final = ", ".join(sorted(permission.value for permission in missing))
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN, detail={"error": f"Your roles do not include this. Missing: {names}"}
    )
