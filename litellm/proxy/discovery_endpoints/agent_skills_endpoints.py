"""Serve skills stored on the proxy as an Agent Skills well-known discovery index.

``npx skills add <proxy url> -a <agent>`` reads ``/.well-known/agent-skills/index.json``
and downloads each entry's archive. Discovery clients send no credentials, so both
routes are unauthenticated and stay off until ``litellm_settings.public_skills_index``
is enabled, which publishes every stored skill to anyone who can reach the proxy.
"""

import asyncio
import re
from collections.abc import Sequence
from itertools import count
from types import MappingProxyType
from typing import Final

from fastapi import APIRouter, Depends, HTTPException, Request, Response

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.models.skills import LiteLLM_SkillsTable
from litellm.proxy.deps.repositories import PluginUploadRepositoryDep
from litellm.proxy.discovery_endpoints.agent_skills_archive import SkillArchive, build_skill_archive
from litellm.proxy.route_metadata import RouteCategory, route_category
from litellm.types.proxy.discovery_endpoints.agent_skills_endpoints import (
    MAX_SKILL_DESCRIPTION_LENGTH,
    MAX_SKILL_NAME_LENGTH,
    AgentSkillsIndex,
    AgentSkillsIndexEntry,
)

MAX_INDEXED_SKILLS: Final = 1000
MAX_CACHED_ARCHIVES: Final = 128
MAX_CACHED_ARCHIVE_BYTES: Final = 512 * 1024
ARCHIVE_CACHE_TTL_SECONDS: Final = 3600

_ARCHIVE_CACHE_ITEM_BACKSTOP_KB: Final = 8 * MAX_CACHED_ARCHIVE_BYTES // 1024

_ARCHIVE_CACHE: Final = InMemoryCache(
    max_size_in_memory=MAX_CACHED_ARCHIVES,
    default_ttl=ARCHIVE_CACHE_TTL_SECONDS,
    max_size_per_item=_ARCHIVE_CACHE_ITEM_BACKSTOP_KB,
)

_NON_SLUG_PATTERN: Final = re.compile(r"[^a-z0-9]+")
_FALLBACK_SKILL_NAME: Final = "skill"

router: Final = APIRouter(tags=["public", "skills"])


class ZipArchiveResponse(Response):
    """Response whose OpenAPI entry declares an application/zip download rather than JSON."""

    media_type = "application/zip"


def ensure_index_enabled() -> None:
    if litellm.public_skills_index is not True:
        raise HTTPException(status_code=404, detail="Not Found")


async def stored_skills() -> Sequence[LiteLLM_SkillsTable]:
    from litellm.llms.litellm_proxy.skills.handler import LiteLLMSkillsHandler

    return await LiteLLMSkillsHandler.list_skills(limit=MAX_INDEXED_SKILLS)


async def stored_skill(skill_id: str) -> LiteLLM_SkillsTable | None:
    from litellm.llms.litellm_proxy.skills.handler import LiteLLMSkillsHandler

    try:
        return await LiteLLMSkillsHandler.get_skill(skill_id)
    except ValueError:
        return None


@router.get(
    "/.well-known/agent-skills/index.json",
    response_model=AgentSkillsIndex,
    dependencies=(Depends(ensure_index_enabled),),
)
@router.get(
    "/.well-known/skills/index.json",
    response_model=AgentSkillsIndex,
    dependencies=(Depends(ensure_index_enabled),),
    include_in_schema=False,
)
async def agent_skills_index(
    request: Request,
    uploads: PluginUploadRepositoryDep,
    skills: Sequence[LiteLLM_SkillsTable] = Depends(stored_skills),
) -> AgentSkillsIndex:
    """Discover public Hub skills and the separately enabled hosted skill store."""
    from litellm.proxy.discovery_endpoints.skill_hub_endpoints import public_hub_entries
    from litellm.proxy.utils import get_custom_url

    installable: Final = await _installable(skills[:MAX_INDEXED_SKILLS])
    names: Final = _deduplicated(tuple(_base_name(skill, archive) for skill, archive in installable))
    legacy: Final = tuple(
        AgentSkillsIndexEntry(
            name=name,
            type="archive",
            description=_description(skill, archive, name),
            url=get_custom_url(
                request_base_url=str(request.base_url),
                route=f"v1/skills/{skill.skill_id}/archive",
            ),
            digest=archive.digest,
        )
        for (skill, archive), name in zip(installable, names, strict=True)
    )
    remaining: Final = MAX_INDEXED_SKILLS - len(legacy)
    hub: Final = (await public_hub_entries(request, uploads))[:remaining] if remaining else ()
    hub_names: Final = _deduplicated(tuple(entry.name for entry in hub), reserved=frozenset(names))
    return AgentSkillsIndex(
        skills=legacy
        + tuple(entry.model_copy(update={"name": name}) for entry, name in zip(hub, hub_names, strict=True))
    )


@router.get(
    "/v1/skills/{skill_id}/archive",
    openapi_extra=route_category(RouteCategory.INFERENCE),
    dependencies=(Depends(ensure_index_enabled),),
    response_class=ZipArchiveResponse,
)
async def agent_skills_archive(
    skill_id: str,
    skill: LiteLLM_SkillsTable | None = Depends(stored_skill),
) -> ZipArchiveResponse:
    """Stored skill upload, repacked so SKILL.md sits at the archive root."""
    archive: Final = await _archive_for(skill) if skill is not None else None
    if archive is None:
        raise HTTPException(status_code=404, detail=f"No installable skill archive for: {skill_id}")

    return ZipArchiveResponse(
        content=archive.content,
        headers=MappingProxyType({"Content-Disposition": f'attachment; filename="{skill_id}.zip"'}),
    )


async def _installable(
    skills: Sequence[LiteLLM_SkillsTable],
) -> tuple[tuple[LiteLLM_SkillsTable, SkillArchive], ...]:
    built: Final = tuple([(skill, await _archive_for(skill)) for skill in reversed(skills)])
    return tuple((skill, archive) for skill, archive in built if archive is not None)


async def _archive_for(skill: LiteLLM_SkillsTable) -> SkillArchive | None:
    if skill.file_content is None:
        return None

    cache_key: Final = None if skill.updated_at is None else f"{skill.skill_id}:{skill.updated_at.isoformat()}"
    cached: Final = None if cache_key is None else _ARCHIVE_CACHE.get_cache(cache_key)
    if isinstance(cached, SkillArchive):
        return cached

    archive: Final = await asyncio.to_thread(build_skill_archive, skill.file_content)
    if archive is None:
        verbose_proxy_logger.warning(
            "Agent Skills index: skipping skill %s, its upload is not a zip holding SKILL.md at the root of a "
            "single top-level folder",
            skill.skill_id,
        )
        return None

    if cache_key is not None and len(archive.content) + len(archive.manifest_content) <= MAX_CACHED_ARCHIVE_BYTES:
        _ARCHIVE_CACHE.set_cache(cache_key, archive)
    return archive


def _base_name(skill: LiteLLM_SkillsTable, archive: SkillArchive) -> str:
    candidates: Final = (archive.declared_name, skill.display_title, skill.skill_id)
    return next(
        (slug for slug in (_slugify(candidate) for candidate in candidates) if slug is not None),
        _FALLBACK_SKILL_NAME,
    )


def _slugify(raw: str | None) -> str | None:
    if raw is None:
        return None
    return _NON_SLUG_PATTERN.sub("-", raw.lower()).strip("-")[:MAX_SKILL_NAME_LENGTH].rstrip("-") or None


def _deduplicated(names: Sequence[str], reserved: frozenset[str] = frozenset()) -> tuple[str, ...]:
    natural_names: Final = frozenset(names) | reserved
    ordinals: Final = MappingProxyType({name: count(1) for name in frozenset(names)})
    used: Final[set[str]] = set(reserved)  # mutable-ok: bounded local allocation avoids rebuilding the set

    def allocate(name: str) -> str:
        selected: Final = (
            name
            if name not in used
            else next(
                candidate
                for candidate in (_with_ordinal(name, ordinal) for ordinal in ordinals[name])
                if candidate not in natural_names and candidate not in used
            )
        )
        used.add(selected)
        return selected

    return tuple(allocate(name) for name in names)


def _with_ordinal(name: str, ordinal: int) -> str:
    if ordinal == 0:
        return name
    suffix: Final = f"-{ordinal + 1}"
    return f"{name[: MAX_SKILL_NAME_LENGTH - len(suffix)].rstrip('-')}{suffix}"


def _description(skill: LiteLLM_SkillsTable, archive: SkillArchive, name: str) -> str:
    candidates: Final = (archive.declared_description, skill.description, skill.display_title)
    chosen: Final = next(
        (candidate.strip() for candidate in candidates if candidate is not None and candidate.strip()),
        name,
    )
    return chosen[:MAX_SKILL_DESCRIPTION_LENGTH]
