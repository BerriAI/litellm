from typing import Final, Literal, Protocol

from litellm.proxy._types import (
    KeyManagementRoutes,
    LiteLLM_TeamTableCachedObj,
    LiteLLM_VerificationToken,
    LiteLLMRoutes,
    LitellmUserRoles,
    ProxyErrorTypes,
    ProxyException,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.auth_checks import get_team_object
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.utils import PrismaClient

BASELINE_TEAM_MEMBER_PERMISSIONS: Final = [
    KeyManagementRoutes.KEY_INFO,
    KeyManagementRoutes.KEY_HEALTH,
]

DEFAULT_TEAM_MEMBER_PERMISSIONS: Final = BASELINE_TEAM_MEMBER_PERMISSIONS

_KNOWN_KEY_MANAGEMENT_ROUTES: Final = frozenset(route.value for route in KeyManagementRoutes)


class _TeamAssignedKey(Protocol):
    @property
    def team_id(self) -> str | None: ...


class TeamMemberPermissionChecks:
    @staticmethod
    def get_permissions_for_team_member(
        team_table: LiteLLM_TeamTableCachedObj,
    ) -> list[KeyManagementRoutes]:
        """
        Returns the permissions for a team member.

        - If team has explicit permissions set (including []), use those
          plus baseline permissions (/key/info, /key/health).
        - If team has no permissions set (None), fall back to
          DEFAULT_TEAM_MEMBER_PERMISSIONS.
        """
        if team_table.team_member_permissions is not None and isinstance(team_table.team_member_permissions, list):
            return list(
                frozenset(
                    KeyManagementRoutes(permission)
                    for permission in team_table.team_member_permissions
                    if permission in _KNOWN_KEY_MANAGEMENT_ROUTES
                )
                | frozenset(BASELINE_TEAM_MEMBER_PERMISSIONS)
            )

        return DEFAULT_TEAM_MEMBER_PERMISSIONS

    @staticmethod
    def _get_list_of_route_enum_as_str(
        route_enum: list[KeyManagementRoutes],
    ) -> list[str]:
        """
        Returns a list of the route enum as a list of strings
        """
        return [route.value for route in route_enum]

    @staticmethod
    async def can_team_member_execute_key_management_endpoint(
        user_api_key_dict: UserAPIKeyAuth,
        route: KeyManagementRoutes,
        prisma_client: PrismaClient,
        user_api_key_cache: UserApiKeyCache,
        existing_key_row: LiteLLM_VerificationToken,
    ):
        """
        Main handler for checking if a team member can update a key
        """
        from litellm.proxy.management_endpoints.key_management_endpoints import (
            get_caller_team_role,
        )

        # 1. Don't execute these checks if the user role is proxy admin
        if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value:
            return

        # 2. Check if the operation is being done on a team key
        if existing_key_row.team_id is None:
            return

        # 3. Get Team Object from DB
        team_table: Final = await get_team_object(
            team_id=existing_key_row.team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=user_api_key_dict.parent_otel_span,
            check_db_only=True,
        )

        caller_team_role: Final = get_caller_team_role(team_table=team_table, user_api_key_dict=user_api_key_dict)

        # 4. Check if the team member has permissions for the endpoint
        has_permission: Final = TeamMemberPermissionChecks.does_team_member_have_permissions_for_endpoint(
            team_member_role=caller_team_role,
            team_table=team_table,
            route=route,
        )
        if not has_permission:
            raise ProxyException(
                message=f"User {user_api_key_dict.user_id} does not belong to team {team_table.team_id}. Team-scoped key management endpoints can only be used for keys in your own team.",
                type=ProxyErrorTypes.team_member_permission_error,
                param=route,
                code=401,
            )

    @staticmethod
    def is_route_granted_to_team_members(team_table: LiteLLM_TeamTableCachedObj, route: str) -> bool:
        granted_routes: Final = TeamMemberPermissionChecks._get_list_of_route_enum_as_str(
            TeamMemberPermissionChecks.get_permissions_for_team_member(team_table=team_table)
        )
        return RouteChecks.check_route_access(route=route, allowed_routes=granted_routes)

    @staticmethod
    def does_team_member_have_permissions_for_endpoint(
        team_member_role: Literal["admin", "user"] | None,
        team_table: LiteLLM_TeamTableCachedObj,
        route: str,
    ) -> bool | None:
        """
        Raises an exception if the team member does not have permissions for calling the endpoint for a team
        """

        # permission checks only run for non-admin users
        # Non-Admin user trying to access information about a team's key
        if team_member_role is None:
            return False
        if team_member_role == "admin":
            return True

        if not TeamMemberPermissionChecks.is_route_granted_to_team_members(team_table=team_table, route=route):
            team_member_permissions: Final = TeamMemberPermissionChecks._get_list_of_route_enum_as_str(
                TeamMemberPermissionChecks.get_permissions_for_team_member(team_table=team_table)
            )
            raise ProxyException(
                message=f"Team member does not have permissions for endpoint: {route}. You only have access to the following endpoints: {team_member_permissions} for team {team_table.team_id}. To create keys for this team, please ask your proxy admin to check the team member permission settings and update the settings to allow team member users to create keys.",
                type=ProxyErrorTypes.team_member_permission_error,
                param=route,
                code=401,
            )

        return True

    @staticmethod
    def enforce_member_can_assign_access_groups(
        user_api_key_dict: UserAPIKeyAuth,
        team_table: LiteLLM_TeamTableCachedObj | None,
        access_group_ids: list[str] | None,
    ) -> None:
        """
        Field-level opt-in gate: a non-admin team member may only set
        `access_group_ids` on a (team) key if their team has opted in by adding
        `KEY_ACCESS_GROUP_ASSIGNMENT` to `team_member_permissions`.

        Bypassed for proxy admins, team admins, and personal (non-team) keys.
        Default-deny: members cannot self-assign access groups until enabled.

        Raises HTTPException(403) when a gated member attempts the assignment.
        """
        from fastapi import HTTPException

        from litellm.proxy.management_endpoints.key_management_endpoints import (
            get_caller_team_role,
        )

        # No-op when the request does not assign any access groups.
        if not access_group_ids:
            return

        # Proxy admins always bypass.
        if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value:
            return

        if team_table is None:
            raise HTTPException(
                status_code=403,
                detail=(
                    "Key is not in a team. Access groups cannot be assigned to "
                    "personal keys by non-admin callers. Disallowed access groups: "
                    f"{sorted(access_group_ids)}."
                ),
            )

        caller_team_role: Final = get_caller_team_role(team_table=team_table, user_api_key_dict=user_api_key_dict)

        if not set(access_group_ids).issubset(team_table.access_group_ids or []):
            raise HTTPException(status_code=403, detail="Access groups must be assigned to the key's team first")

        # Team admins always bypass (consistent with other member-permission checks).
        if caller_team_role == "admin":
            return

        permissions: Final = (
            TeamMemberPermissionChecks._get_list_of_route_enum_as_str(
                TeamMemberPermissionChecks.get_permissions_for_team_member(
                    team_table=team_table,
                )
            )
            if caller_team_role is not None
            else []
        )

        if KeyManagementRoutes.KEY_ACCESS_GROUP_ASSIGNMENT.value not in permissions:
            raise HTTPException(
                status_code=403,
                detail=(
                    "Team members cannot assign access groups to keys for team "
                    f"{team_table.team_id}. Ask a team or proxy admin to enable the "
                    f"'{KeyManagementRoutes.KEY_ACCESS_GROUP_ASSIGNMENT.value}' team "
                    "member permission to allow this."
                ),
            )

    @staticmethod
    async def user_belongs_to_keys_team(
        user_api_key_dict: UserAPIKeyAuth,
        existing_key_row: _TeamAssignedKey,
    ) -> bool:
        """
        Returns True if the user belongs to the team that the key is assigned to
        """
        from litellm.proxy.management_endpoints.key_management_endpoints import (
            get_caller_team_role,
        )
        from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

        if existing_key_row.team_id is None:
            return False
        team_table: Final = await get_team_object(
            team_id=existing_key_row.team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=user_api_key_dict.parent_otel_span,
            check_db_only=True,
        )

        caller_team_role: Final = get_caller_team_role(team_table=team_table, user_api_key_dict=user_api_key_dict)
        return caller_team_role is not None

    @staticmethod
    def get_all_available_team_member_permissions() -> list[str]:
        """
        Returns all available team member permissions
        """
        all_available_permissions: Final = []
        for route in LiteLLMRoutes.key_management_routes.value:
            all_available_permissions.append(route)
        return all_available_permissions

    @staticmethod
    def default_team_member_permissions() -> list[str]:
        return [route.value for route in DEFAULT_TEAM_MEMBER_PERMISSIONS]
