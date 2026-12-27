"""Add an authenticated user to a resolved team through the transactional membership repository."""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict

from litellm._logging import verbose_proxy_logger
from litellm.models.team import LiteLLM_TeamTable
from litellm.proxy.auth.auth_checks import delete_cache_team_object, get_team_object
from litellm.proxy.common_utils.cache_invalidation_pubsub import evict_and_broadcast
from litellm.proxy.common_utils.timezone_utils import get_budget_reset_time
from litellm.repositories.budget_repository import BudgetRepository
from litellm.repositories.team_membership_repository import MemberAdded, NewMemberBudget, TeamMembershipRepository
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.auth.user_roles import LitellmUserRoles

if TYPE_CHECKING:
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.utils import PrismaClient, ProxyLogging


class _TeamMetadata(BaseModel):
    model_config = ConfigDict(from_attributes=True, frozen=True)

    metadata: Mapping[str, object] | None = None


def _default_member_budget_id(team: LiteLLM_TeamTable) -> str | None:
    budget_id: Final = (_TeamMetadata.model_validate(team).metadata or {}).get("team_member_budget_id")
    return budget_id if isinstance(budget_id, str) else None


async def _member_budget(
    client: PrismaClient, team: LiteLLM_TeamTable, created_by: str
) -> tuple[str | None, NewMemberBudget | None]:
    from litellm.proxy.management_helpers.utils import reject_budget_windows

    default_id: Final = _default_member_budget_id(team)
    default: Final = (
        await BudgetRepository(client).find_team_member_default_row(default_id) if default_id is not None else None
    )
    if not team.default_team_member_models:
        if default is None:
            return None, None
        reject_budget_windows(default)
        return default_id, None

    window: Final = default.get("budget_duration") if default is not None else None
    duration: Final = window if isinstance(window, str) and window else None
    budget: Final = NewMemberBudget(
        budget_id=str(uuid.uuid4()),
        created_by=created_by,
        updated_by=created_by,
        allowed_models=tuple(team.default_team_member_models),
        budget_duration=duration,
        budget_reset_at=get_budget_reset_time(budget_duration=duration) if duration else None,
    )
    return budget.budget_id, budget


async def add_team_member(
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
    litellm_proxy_admin_name: str,
    user_id: str,
    team_id: str,
) -> None:
    from litellm.proxy.management_endpoints.team_endpoints import (  # noqa: PLC0415  # team endpoints import auth
        emit_team_members_metric,
        evict_created_membership_caches,
        schedule_team_member_add_audit_logs,
    )

    stored_team: Final = await get_team_object(
        team_id=team_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        parent_otel_span=None,
        proxy_logging_obj=proxy_logging_obj,
        check_cache_only=False,
        check_db_only=True,
    )
    team: Final = LiteLLM_TeamTable.model_validate(stored_team.model_dump())
    if any(member.user_id == user_id for member in team.members_with_roles):
        verbose_proxy_logger.debug("User %s is already a member of team %s", user_id, team_id)
        return

    admin: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    budget_id, own_budget = await _member_budget(prisma_client, team, admin.user_id or litellm_proxy_admin_name)
    added: Final = await TeamMembershipRepository(prisma_client).add_member(
        user_id, team_id, budget_id=budget_id, own_budget=own_budget
    )
    if not isinstance(added, MemberAdded):
        if added == "already_member":
            verbose_proxy_logger.debug("User %s is already a member of team %s", user_id, team_id)
            return
        gone: Final = f"Team={team_id}" if added == "team_missing" else f"User={user_id}"
        raise HTTPException(status_code=404, detail={"error": f"{gone} was deleted while this member add was running"})

    await delete_cache_team_object(
        team_id=team_id,
        team_alias=team.team_alias,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )
    await evict_and_broadcast(cache_keys=(user_id,), user_api_key_cache=user_api_key_cache)
    await evict_created_membership_caches(user_ids=(user_id,), team_id=team_id, user_api_key_cache=user_api_key_cache)
    emit_team_members_metric(team.model_copy(update={"members_with_roles": list(added.roster)}))
    schedule_team_member_add_audit_logs(
        team_id=team_id,
        team_alias=team.team_alias,
        updated_users=(),
        existing_user_ids=frozenset((user_id,)),
        before_members=added.roster[:-1],
        after_members=added.roster,
        user_api_key_dict=admin,
        litellm_proxy_admin_name=litellm_proxy_admin_name,
    )
    verbose_proxy_logger.debug("Successfully added user %s to team %s", user_id, team_id)
