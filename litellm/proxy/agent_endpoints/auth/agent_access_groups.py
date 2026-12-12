import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, TypeAlias

from fastapi import HTTPException

from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import LiteLLM_AccessGroupTable

if TYPE_CHECKING:
    from litellm.types.agents import AgentResponse

AccessGroupIds: TypeAlias = tuple[str, ...]
AccessGroupIdsLoader: TypeAlias = Callable[[str], Awaitable[AccessGroupIds]]
LoadedAccessGroup: TypeAlias = LiteLLM_AccessGroupTable | None
AccessGroupLoader: TypeAlias = Callable[[str], Awaitable[LoadedAccessGroup]]


@dataclass(frozen=True, slots=True)
class AgentAccessGroupCeiling:
    """Everything the agent's attached access groups allow. An empty set denies that resource kind."""

    access_group_ids: AccessGroupIds
    models: frozenset[str]
    mcp_server_ids: frozenset[str]
    agent_ids: frozenset[str]
    access_groups: tuple[LiteLLM_AccessGroupTable, ...] = ()


CeilingResolver: TypeAlias = Callable[[str], Awaitable[AgentAccessGroupCeiling | None]]


class _MissingGroup:
    __slots__ = ()


_MISSING: Final = _MissingGroup()


async def _registry_access_group_ids(agent_id: str) -> AccessGroupIds:
    from litellm.proxy.common_utils.registry_read_through import get_agent_with_read_through

    agent: Final = await get_agent_with_read_through(agent_id)
    return tuple(agent.access_group_ids or ()) if agent is not None else ()


@dataclass(frozen=True, slots=True)
class AgentGrantLinks:
    """Permission and group links from one agent row. Only a missing row uses registry groups."""

    object_permission_id: str | None
    access_group_ids: AccessGroupIds | None

    async def resolve_ceiling(self, agent_id: str) -> AgentAccessGroupCeiling | None:
        async def group_ids(agent_id: str) -> AccessGroupIds:
            if self.access_group_ids is None:
                return await _registry_access_group_ids(agent_id)
            return self.access_group_ids

        ceiling: Final = await resolve_agent_access_group_ceiling(agent_id, group_ids, check_db_only=True)
        # An edit may also update the linked permission in place while we expand the grants.
        if await read_agent_grant_links(agent_id) != self:
            raise RuntimeError("Agent links changed during grant validation")
        return ceiling


async def read_agent_grant_links(agent_id: str) -> AgentGrantLinks:
    from litellm.proxy.db.db_lookup_gate import bounded_db_lookup
    from litellm.proxy.proxy_server import prisma_client
    from litellm.repositories.table_repositories import AgentsRepository

    agent: Final = await bounded_db_lookup(
        AgentsRepository(prisma_client, use_writer=True).table.find_unique(where={"agent_id": agent_id}),
        name="agent_grant_links",
    )
    if agent is None:
        return AgentGrantLinks(None, None)
    return AgentGrantLinks(agent.object_permission_id, tuple(agent.access_group_ids or ()))


async def _load_access_group(access_group_id: str, *, check_db_only: bool = False) -> LoadedAccessGroup:
    from litellm.proxy.auth.auth_checks import AccessGroupNotFoundError, get_access_object
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    if prisma_client is None:
        verbose_proxy_logger.warning("Agent access group %s cannot be loaded without a DB", access_group_id)
        return None
    try:
        return await get_access_object(
            access_group_id=access_group_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
            check_db_only=check_db_only,
        )
    except AccessGroupNotFoundError:
        raise
    except HTTPException as e:
        if check_db_only:
            raise
        verbose_proxy_logger.warning(
            "Agent access group %s could not be loaded, treating it as empty: %s", access_group_id, e.detail
        )
        return None


async def resolve_agent_access_group_ceiling(
    agent_id: str,
    load_access_group_ids: AccessGroupIdsLoader = _registry_access_group_ids,
    load_access_group: AccessGroupLoader = _load_access_group,
    *,
    check_db_only: bool = False,
) -> AgentAccessGroupCeiling | None:
    """``None`` when the agent has no access groups attached, so nothing is capped. A named group that
    provably does not exist is dropped from the ceiling, it grants and bounds nothing, while a group
    that exists but could not be read stays named and loads as ``None``. The ceiling itself stays once
    any group is named, so an agent whose every group is missing is still capped to nothing."""
    named_ids: Final = await load_access_group_ids(agent_id)
    if not named_ids:
        return None

    from litellm.proxy.auth.auth_checks import AccessGroupNotFoundError

    async def load(group_id: str) -> LoadedAccessGroup | _MissingGroup:
        try:
            return await (
                _load_access_group(group_id, check_db_only=True) if check_db_only else load_access_group(group_id)
            )
        except AccessGroupNotFoundError:
            return _MISSING

    results: Final = await asyncio.gather(*(load(group_id) for group_id in named_ids))
    access_group_ids: Final = tuple(
        group_id for group_id, result in zip(named_ids, results, strict=True) if not isinstance(result, _MissingGroup)
    )
    groups: Final = tuple(result for result in results if isinstance(result, LiteLLM_AccessGroupTable))
    return AgentAccessGroupCeiling(
        access_group_ids=access_group_ids,
        models=frozenset(model for group in groups for model in group.access_model_names),
        mcp_server_ids=frozenset(server_id for group in groups for server_id in group.access_mcp_server_ids),
        agent_ids=frozenset(target_id for group in groups for target_id in group.access_agent_ids),
        access_groups=groups,
    )


async def resolve_managed_agent_ceilings(agent: "AgentResponse") -> tuple[AgentAccessGroupCeiling, ...]:
    async def authoritative_group(group_id: str) -> LoadedAccessGroup:
        return await _load_access_group(group_id, check_db_only=True)

    async def manual_ids(_agent_id: str) -> AccessGroupIds:
        return tuple(agent.access_group_ids or ())

    manual: Final = await resolve_agent_access_group_ceiling(
        agent.agent_id, load_access_group_ids=manual_ids, load_access_group=authoritative_group
    )
    return (manual,) if manual is not None else ()
