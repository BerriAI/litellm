"""
Handler for LiteLLM database-backed skills operations.

This module contains the actual database operations for skills CRUD.
Used by the transformation layer and skills injection hook.
"""

import uuid
from collections.abc import Sequence
from typing import Final

from litellm._logging import verbose_logger
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.litellm_core_utils.resource_ownership import (
    get_primary_resource_owner_scope,
    get_resource_owner_scopes,
    is_proxy_admin,
    user_can_access_resource_owner,
)
from litellm.llms.litellm_proxy.skills.constants import (
    LITELLM_SKILL_ID_PREFIX,
    MAX_SKILLS_PER_SEARCH,
)
from litellm.models.skills import LiteLLM_SkillsTable, NewSkillRequest
from litellm.repositories import rows as database_rows
from litellm.repositories.table_repositories import SkillsRepository
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

# Skills are looked up on every chat completion that has skills enabled
# (`SkillsInjectionHook` calls ``fetch_skill_from_db``). 60s LRU/TTL cache
# absorbs the hot read before it reaches Prisma. ``_NEGATIVE_SKILL_SENTINEL``
# lets us cache a true "skill does not exist" so repeated misses also
# avoid the DB — ``InMemoryCache`` returns ``None`` indistinguishably for
# "miss" and "cached as None".
_NEGATIVE_SKILL_SENTINEL: Final = "__litellm_skill_not_found__"
_SKILL_CACHE: Final = InMemoryCache(max_size_in_memory=10000, default_ttl=60)


def _prisma_skill_to_litellm(prisma_skill) -> LiteLLM_SkillsTable:
    """Convert a Prisma skill record to LiteLLM_SkillsTable.

    Handles Base64 decoding of file_content field — model_dump() converts
    Base64 fields to base64-encoded strings.
    """
    import base64

    data: Final = prisma_skill.model_dump()

    if data.get("file_content") is not None:
        if isinstance(data["file_content"], str):
            data["file_content"] = base64.b64decode(data["file_content"])

    return LiteLLM_SkillsTable(**data)


class LiteLLMSkillsHandler:
    """CRUD for skills stored in ``litellm_skillstable``."""

    @staticmethod
    async def _get_prisma_client():
        from litellm.proxy.proxy_server import prisma_client

        if prisma_client is None:
            raise ValueError("Prisma client is not initialized. Database connection required for LiteLLM skills.")
        return prisma_client

    @staticmethod
    async def create_skill(
        data: NewSkillRequest,
        user_id: str | None = None,
        user_api_key_dict: UserAPIKeyAuth | None = None,
    ) -> LiteLLM_SkillsTable:
        prisma_client: Final = await LiteLLMSkillsHandler._get_prisma_client()

        skill_id: Final = f"{LITELLM_SKILL_ID_PREFIX}{uuid.uuid4()}"
        owner: Final = get_primary_resource_owner_scope(user_api_key_dict) or user_id
        if owner is None:
            # Identity-less callers (no user_id / team_id / org_id /
            # api_key / token) can't be uniquely stamped on the row.
            # Stamping a placeholder would let any two such callers see
            # each other's skills via the shared owner. ValueError keeps
            # this module FastAPI-free per the project layering rule.
            raise ValueError("Unable to record skill ownership: caller has no identity scope.")

        skill_data: Final[dict[str, object]] = {
            "skill_id": skill_id,
            "display_title": data.display_title,
            "description": data.description,
            "instructions": data.instructions,
            "source": "custom",
            "created_by": owner,
            "updated_by": owner,
        }

        if data.metadata is not None:
            from litellm.litellm_core_utils.safe_json_dumps import safe_dumps

            skill_data["metadata"] = safe_dumps(data.metadata)

        if data.file_content is not None:
            from prisma.fields import Base64

            skill_data["file_content"] = Base64.encode(data.file_content)
        if data.file_name is not None:
            skill_data["file_name"] = data.file_name
        if data.file_type is not None:
            skill_data["file_type"] = data.file_type

        verbose_logger.debug("LiteLLMSkillsHandler: Creating skill %s with title=%s", skill_id, data.display_title)

        new_skill: Final = await SkillsRepository(prisma_client).table.create(data=skill_data)
        return _prisma_skill_to_litellm(new_skill)

    @staticmethod
    async def list_skills(
        limit: int = 20,
        offset: int = 0,
        user_api_key_dict: UserAPIKeyAuth | None = None,
    ) -> list[LiteLLM_SkillsTable]:
        prisma_client: Final = await LiteLLMSkillsHandler._get_prisma_client()

        verbose_logger.debug("LiteLLMSkillsHandler: Listing skills with limit=%s, offset=%s", limit, offset)

        owner_scopes: Final = (
            get_resource_owner_scopes(user_api_key_dict)
            if user_api_key_dict is not None and not is_proxy_admin(user_api_key_dict)
            else None
        )
        if owner_scopes is not None and not owner_scopes:
            return []

        skills: Final = await SkillsRepository(prisma_client).table.find_many(
            take=limit,
            skip=offset,
            order={"created_at": "desc"},
            where={"created_by": {"in": owner_scopes}} if owner_scopes else None,
        )
        return [_prisma_skill_to_litellm(s) for s in skills]

    @staticmethod
    async def list_skills_for_search(
        user_api_key_dict: UserAPIKeyAuth | None = None,
    ) -> Sequence[LiteLLM_SkillsTable]:
        """Every skill the caller can access, for ranking. Same owner-scope filter as
        ``list_skills``, but unpaginated (up to ``MAX_SKILLS_PER_SEARCH``) since a query
        must be scored against the whole accessible set, not one page of it."""
        return await LiteLLMSkillsHandler.list_skills(
            limit=MAX_SKILLS_PER_SEARCH,
            offset=0,
            user_api_key_dict=user_api_key_dict,
        )

    @staticmethod
    async def _load_skill(skill_id: str) -> object | None:
        """Cache-first read of the Prisma skill row. Owner-scope filtering
        happens on the cached row, so the cache is per-skill not per-caller.
        """
        cached: Final = _SKILL_CACHE.get_cache(skill_id)
        if cached == _NEGATIVE_SKILL_SENTINEL:
            return None
        if cached is not None:
            return cached

        prisma_client: Final = await LiteLLMSkillsHandler._get_prisma_client()
        skill: Final = await database_rows.SkillsRowsRepository(prisma_client).record_by_skill_id(skill_id)
        _SKILL_CACHE.set_cache(skill_id, skill if skill is not None else _NEGATIVE_SKILL_SENTINEL)
        return skill

    @staticmethod
    async def get_skill(
        skill_id: str,
        user_api_key_dict: UserAPIKeyAuth | None = None,
    ) -> LiteLLM_SkillsTable:
        verbose_logger.debug("LiteLLMSkillsHandler: Getting skill %s", skill_id)

        skill: Final = await LiteLLMSkillsHandler._load_skill(skill_id)
        # Same "not found" message for both "missing" and "cross-tenant"
        # so callers can't enumerate skill IDs they don't own.
        if skill is None or not user_can_access_resource_owner(getattr(skill, "created_by", None), user_api_key_dict):
            raise ValueError(f"Skill not found: {skill_id}")

        return _prisma_skill_to_litellm(skill)

    @staticmethod
    async def delete_skill(
        skill_id: str,
        user_api_key_dict: UserAPIKeyAuth | None = None,
    ) -> dict[str, str]:
        prisma_client: Final = await LiteLLMSkillsHandler._get_prisma_client()
        verbose_logger.debug("LiteLLMSkillsHandler: Deleting skill %s", skill_id)

        skill: Final = await LiteLLMSkillsHandler._load_skill(skill_id)
        if skill is None or not user_can_access_resource_owner(getattr(skill, "created_by", None), user_api_key_dict):
            raise ValueError(f"Skill not found: {skill_id}")

        await database_rows.SkillsRowsRepository(prisma_client).delete_by_skill_id(skill_id)
        _SKILL_CACHE.set_cache(skill_id, _NEGATIVE_SKILL_SENTINEL)

        return {"id": skill_id, "type": "skill_deleted"}

    @staticmethod
    async def fetch_skill_from_db(
        skill_id: str,
        user_api_key_dict: UserAPIKeyAuth | None = None,
    ) -> LiteLLM_SkillsTable | None:
        """Skills-injection-hook helper: returns None instead of raising on
        not-found / not-authorized so the hook can silently skip."""
        try:
            return await LiteLLMSkillsHandler.get_skill(skill_id, user_api_key_dict=user_api_key_dict)
        except ValueError:
            return None
        except Exception as e:
            verbose_logger.warning("LiteLLMSkillsHandler: Error fetching skill %s: %s", skill_id, e)
            return None
