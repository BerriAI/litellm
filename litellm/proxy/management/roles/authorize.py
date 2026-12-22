"""What roles add to a caller. A role only widens today's rules, so roles that cannot be read add nothing."""

from functools import cache
from itertools import chain
from typing import Final

from fastapi import Request

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import attribute_or_none
from litellm.models.role import HeldRole
from litellm.proxy._types import UI_TEAM_ID, UserAPIKeyAuth
from litellm.proxy.db.db_lookup_gate import DBLookupStallTracker, bounded_db_lookup
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler
from litellm.proxy.management.roles.feature_flag import roles_enabled
from litellm.proxy.management.roles.permissions import BUILT_IN_ROLES, Permission, known_permissions
from litellm.repositories.role_repository import RoleRepository

# Set on requests the gateway makes for an MCP client, which never use roles.
WITHOUT_ROLES_SCOPE_KEY: Final = "litellm_without_roles"
# A key limited to certain routes gets none of these: each would give it more on a route it can already reach.
_NOT_FOR_LIMITED_KEYS: Final = frozenset(
    {
        Permission.MCP_SERVER_READ,
        Permission.MCP_SERVER_HEALTH_RUN,
        Permission.MCP_SUBMISSION_READ,
        Permission.MCP_TOOLSET_READ,
        Permission.GUARDRAIL_TEST,
    }
)
# The table does not exist, or the gateway's database login was never given it.
_NOT_SET_UP: Final = frozenset({"42P01", "42501"})
# Its own tracker, so a slow role read is not counted as a stall of the reads that sign-in needs.
_STALLS: Final = DBLookupStallTracker()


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
    """An agent's key acts for the agent. A team's admins can reissue its keys, whoever a key names."""
    if caller.agent_id is not None:
        return False
    signed_in: Final = caller.is_session_token or caller.via_oauth2_introspection
    return signed_in or caller.token is None or caller.team_id in (None, UI_TEAM_ID)


async def permissions_from_roles(request: Request, caller: UserAPIKeyAuth) -> frozenset[Permission]:
    """What the caller's roles grant them, read now from the primary. A read that fails grants nothing."""
    from litellm.proxy.proxy_server import prisma_client

    if not roles_enabled() or prisma_client is None:
        return frozenset()
    if caller.user_id is None or request.scope.get(WITHOUT_ROLES_SCOPE_KEY) or not _is_the_person(caller):
        return frozenset()
    try:
        roles: Final = await bounded_db_lookup(
            RoleRepository(prisma_client).held_roles(caller.user_id), name="role", tracker=_STALLS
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
