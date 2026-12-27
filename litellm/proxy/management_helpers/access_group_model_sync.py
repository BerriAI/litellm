"""
Keep `litellm_accessgrouptable.access_model_names` pointing at deployment names that still exist.

Unified access groups store model names, not ids, so a deployment rename or delete that leaves
the arrays alone strands every group on a name nothing serves any more.
"""

from collections.abc import Sequence
from typing import Final, Protocol

from litellm.proxy.management_helpers.access_group_team_sync import invalidate_access_group_caches
from litellm.repositories import rows as database_rows
from litellm.router import Router
from litellm.types.llms.base import LiteLLMBaseModel


class _TouchedGroupRow(LiteLLMBaseModel):
    access_group_id: str


class _DeploymentCountRow(LiteLLMBaseModel):
    deployment_count: int


class RawExecutor(Protocol):
    async def query_raw(self, query: str, *args: str) -> Sequence[object]: ...


def _config_sourced_sibling(llm_router: Router, deployment_id: str, model_id: str) -> bool:
    if deployment_id == model_id:
        return False
    deployment: Final = llm_router.registry().deployment(deployment_id)
    return deployment is not None and not deployment.model_info.db_model


def _served_by_a_config_deployment(llm_router: Router | None, model_name: str, model_id: str) -> bool:
    if llm_router is None:
        return False
    return any(
        _config_sourced_sibling(llm_router, deployment_id, model_id)
        for deployment_id in llm_router.registry().names(model_name, kind="ids")
    )


async def still_backed(prisma_client: object, llm_router: Router | None, model_name: str, model_id: str) -> bool:
    if _served_by_a_config_deployment(llm_router, model_name, model_id):
        return True
    count_rows: Final = await database_rows.ProxyModelRowsRepository(prisma_client).backing_deployments(model_name)
    return any(_DeploymentCountRow.model_validate(row).deployment_count > 0 for row in count_rows)


async def _invalidate_groups(touched_rows: Sequence[object]) -> None:
    await invalidate_access_group_caches(
        tuple(_TouchedGroupRow.model_validate(row).access_group_id for row in touched_rows)
    )


async def sync_access_groups_for_renamed_model(
    prisma_client: object,
    *,
    model_id: str,
    old_name: str,
    new_name: str,
    llm_router: Router | None,
) -> None:
    if old_name == new_name:
        return
    old_name_still_backed: Final = await still_backed(prisma_client, llm_router, old_name, model_id)
    groups: Final = database_rows.AccessGroupRowsRepository(prisma_client)
    await _invalidate_groups(
        await groups.add_model_name(old_name, new_name)
        if old_name_still_backed
        else await groups.replace_model_name(old_name, new_name)
    )


async def sync_access_groups_for_deleted_model(
    prisma_client: object,
    *,
    model_id: str,
    model_name: str,
    llm_router: Router | None,
) -> None:
    if await still_backed(prisma_client, llm_router, model_name, model_id):
        return
    await _invalidate_groups(await database_rows.AccessGroupRowsRepository(prisma_client).drop_model_name(model_name))
