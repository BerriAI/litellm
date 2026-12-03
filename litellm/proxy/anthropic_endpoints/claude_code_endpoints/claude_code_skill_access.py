"""
Claude Code marketplace visibility: enabled plugins are public, disabled plugins
are private and resolve only for proxy admins or keys granted them via
``object_permission.skills`` or via ``access_skill_names`` on an access group
attached to the key or its team. Dashboard sessions inherit their user's and live teams' grants.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Protocol, TypeAlias

from pydantic import TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import UI_TEAM_ID, LiteLLM_ObjectPermissionTable, UserAPIKeyAuth
from litellm.proxy.common_utils.resource_ownership import is_proxy_admin
from litellm.proxy.management.teams.authz import is_team_member
from litellm.proxy.mcp_server.ui_session_utils import is_ui_session_credential

if TYPE_CHECKING:
    from prisma.types import LiteLLM_ClaudeCodePluginTableWhereInput

    from litellm.proxy._types import LiteLLM_TeamTable, LiteLLM_UserTable


class _SkillRecord(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def enabled(self) -> bool: ...


def _skills_of(permission: LiteLLM_ObjectPermissionTable | None) -> frozenset[str]:
    return frozenset(permission.skills or ()) if permission is not None else frozenset()


@dataclass(frozen=True, slots=True)
class AccessGroupSkills:
    """Plugin names inherited from access groups, split by the scope the group is attached to."""

    key: frozenset[str] = frozenset()
    team: frozenset[str] = frozenset()
    unresolved: bool = False
    """A listed group returned no row, so the policy is incomplete and only public plugins show."""


NO_ACCESS_GROUP_SKILLS: Final = AccessGroupSkills()


def granted_skills(
    user_api_key_dict: UserAPIKeyAuth, inherited: AccessGroupSkills = NO_ACCESS_GROUP_SKILLS
) -> frozenset[str]:
    """Key grant intersected with the team grant when both are non-empty; either alone applies as is.

    An empty list is the Prisma column default, so it means "no private grants configured here".
    """
    key_skills: Final = _skills_of(user_api_key_dict.object_permission) | inherited.key
    team_skills: Final = _skills_of(user_api_key_dict.team_object_permission) | inherited.team
    match (bool(key_skills), bool(team_skills)):
        case (True, True):
            return key_skills & team_skills
        case (True, False):
            return key_skills
        case _:
            return team_skills


@dataclass(frozen=True, slots=True)
class SkillVisibility:
    granted: frozenset[str]
    sees_private: bool
    explicit_grants_only: bool = False

    def allows(self, skill: _SkillRecord) -> bool:
        return skill.name in self.granted or (not self.explicit_grants_only and (skill.enabled or self.sees_private))

    def where(self) -> "LiteLLM_ClaudeCodePluginTableWhereInput":
        if self.explicit_grants_only:
            return {"name": {"in": sorted(self.granted)}}
        if self.sees_private:
            return {}
        if not self.granted:
            return {"enabled": True}
        return {"OR": [{"enabled": True}, {"name": {"in": sorted(self.granted)}}]}


PUBLIC_ONLY: Final = SkillVisibility(granted=frozenset(), sees_private=False)


def skill_visibility(
    user_api_key_dict: UserAPIKeyAuth | None, inherited: AccessGroupSkills = NO_ACCESS_GROUP_SKILLS
) -> SkillVisibility:
    if user_api_key_dict is None:
        return PUBLIC_ONLY
    if user_api_key_dict.is_delegated:
        return SkillVisibility(
            granted=frozenset() if inherited.unresolved else granted_skills(user_api_key_dict, inherited),
            sees_private=False,
            explicit_grants_only=True,
        )
    if is_proxy_admin(user_api_key_dict):
        return SkillVisibility(granted=frozenset(), sees_private=True)
    if inherited.unresolved:
        return PUBLIC_ONLY
    return SkillVisibility(granted=granted_skills(user_api_key_dict, inherited), sees_private=False)


async def _team_object(user_api_key_dict: UserAPIKeyAuth, check_db_only: bool) -> "LiteLLM_TeamTable | None":
    from litellm.proxy.auth.auth_checks import TeamNotFoundError, get_team_object
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    team_id: Final = user_api_key_dict.team_id
    if not team_id or team_id == UI_TEAM_ID or prisma_client is None:
        return None
    try:
        team_obj: Final = await get_team_object(
            team_id=team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=user_api_key_dict.parent_otel_span,
            proxy_logging_obj=proxy_logging_obj,
            check_db_only=check_db_only,
        )
    except TeamNotFoundError:
        return None
    return None if team_obj.blocked else team_obj


async def _team_group_skills(
    team: "LiteLLM_TeamTable | None", check_db_only: bool, *, include_assigned: bool = False
) -> frozenset[str]:
    from litellm.proxy.auth.auth_checks import get_skill_names_from_access_groups
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache
    from litellm.repositories.access_group_repository import AccessGroupRepository

    if team is None:
        return frozenset()
    assigned: Final = (
        await AccessGroupRepository(prisma_client, use_writer=check_db_only).find_ids_assigned_to_team(team.team_id)
        if include_assigned and prisma_client is not None
        else ()
    )
    return await get_skill_names_from_access_groups(
        access_group_ids=tuple(dict.fromkeys((*(team.access_group_ids or ()), *assigned))),
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
        check_db_only=check_db_only,
        strict_errors=True,
    )


async def _ui_team_skills(caller: UserAPIKeyAuth, team_id: str) -> frozenset[str]:
    try:
        team: Final = await _team_object(caller.model_copy(update={"team_id": team_id}), check_db_only=True)
        if team is None or not is_team_member(caller, team):
            return frozenset()
        inherited: Final = await _team_group_skills(team, check_db_only=True)
    except Exception:  # noqa: BLE001  # a failed team source grants nothing without removing independent sources
        verbose_proxy_logger.warning("Cannot resolve dashboard team's skill grants")
        return frozenset()
    return _skills_of(team.object_permission) | inherited


async def _user_permission(
    user: "LiteLLM_UserTable", caller: UserAPIKeyAuth, *, strict: bool = False
) -> LiteLLM_ObjectPermissionTable | None:
    from litellm.proxy.auth.auth_checks import get_object_permission
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    if not user.object_permission_id:
        return user.object_permission
    try:
        permission: Final = await get_object_permission(
            object_permission_id=user.object_permission_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=caller.parent_otel_span,
            proxy_logging_obj=proxy_logging_obj,
            check_db_only=True,
        )
    except Exception:  # noqa: BLE001  # an unreadable direct grant must not fall back to cached permission
        if strict:
            raise
        verbose_proxy_logger.warning("Cannot resolve dashboard user's skill permission")
        return None
    return permission


async def _ui_skill_visibility(caller: UserAPIKeyAuth) -> SkillVisibility:
    from litellm.proxy.auth.auth_checks import get_user_object
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    if prisma_client is None:
        return PUBLIC_ONLY
    try:
        user: Final = await get_user_object(
            user_id=caller.user_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            user_id_upsert=False,
            parent_otel_span=caller.parent_otel_span,
            proxy_logging_obj=proxy_logging_obj,
            check_db_only=True,
        )
    except Exception:  # noqa: BLE001  # missing or unreadable user identity cannot establish private grants
        verbose_proxy_logger.warning("Cannot resolve dashboard user's skill grants")
        return PUBLIC_ONLY
    if user is None:
        return PUBLIC_ONLY
    metadata: Final = TypeAdapter(dict[str, object]).validate_python(
        user.model_dump(include={"metadata"})["metadata"] or {}
    )
    if metadata.get("scim_active") is False:
        return PUBLIC_ONLY
    own: Final = _skills_of(await _user_permission(user, caller))
    teams: Final = [await _ui_team_skills(caller, team_id) for team_id in frozenset(user.teams) if team_id]
    return SkillVisibility(granted=own.union(*teams), sees_private=False)


async def _delegated_skill_visibility(caller: UserAPIKeyAuth) -> SkillVisibility:
    from litellm.proxy.auth.auth_checks import get_user_object
    from litellm.proxy.auth.connected_app_admission import ConnectedAdmissionError
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    try:
        user: Final = await get_user_object(
            user_id=caller.user_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            user_id_upsert=False,
            parent_otel_span=caller.parent_otel_span,
            proxy_logging_obj=proxy_logging_obj,
            check_db_only=True,
        )
        team: Final = await _team_object(caller, check_db_only=True)
        if user is None or (caller.team_id is not None and team is None):
            raise ConnectedAdmissionError("gateway_policy_unavailable", 503)
        permission: Final = await _user_permission(user, caller, strict=True)
        inherited: Final = await _team_group_skills(team, check_db_only=True, include_assigned=True)
        context_grants: Final = (
            _skills_of(permission) | _skills_of(team.object_permission if team else None) | inherited
        )
        return skill_visibility(caller, AccessGroupSkills(key=context_grants))
    except ConnectedAdmissionError:
        raise
    except Exception as exc:
        raise ConnectedAdmissionError("gateway_policy_unavailable", 503) from exc


async def access_group_skills(user_api_key_dict: UserAPIKeyAuth) -> AccessGroupSkills:
    """Resolve ``access_skill_names`` of the groups attached to the key and to its team.

    Key-side groups count only when the group lists the key or its team as an owner, same as
    the model and MCP checks, so a key cannot claim a group it was never assigned to.
    """
    from litellm.proxy.auth.auth_checks import (
        AccessGroupNotFoundError,
        get_authorized_resources_from_key_access_groups,
    )
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        return NO_ACCESS_GROUP_SKILLS
    check_db_only: Final = bool(user_api_key_dict.requires_fresh_policy)
    team_obj: Final = await _team_object(user_api_key_dict, check_db_only)
    try:
        key_skills: Final = frozenset(
            await get_authorized_resources_from_key_access_groups(
                valid_token=user_api_key_dict,
                team_object=team_obj,
                resource_field="access_skill_names",
                check_db_only=check_db_only,
                strict_errors=True,
            )
        )
        team_skills: Final = await _team_group_skills(team_obj, check_db_only)
        return AccessGroupSkills(key=key_skills, team=team_skills)
    except AccessGroupNotFoundError:
        return AccessGroupSkills(unresolved=True)


AccessGroupSkillsLoader: TypeAlias = Callable[[UserAPIKeyAuth], Awaitable[AccessGroupSkills]]


async def resolve_skill_visibility(
    user_api_key_dict: UserAPIKeyAuth | None,
    load_access_group_skills: AccessGroupSkillsLoader = access_group_skills,
) -> SkillVisibility:
    """Resolve credential-scoped grants, or live user/team grants for a dashboard session."""
    if user_api_key_dict is not None and user_api_key_dict.is_delegated:
        return await _delegated_skill_visibility(user_api_key_dict)
    if user_api_key_dict is None or is_proxy_admin(user_api_key_dict):
        return skill_visibility(user_api_key_dict)
    if is_ui_session_credential(user_api_key_dict):
        return await _ui_skill_visibility(user_api_key_dict)
    return skill_visibility(user_api_key_dict, await load_access_group_skills(user_api_key_dict))
