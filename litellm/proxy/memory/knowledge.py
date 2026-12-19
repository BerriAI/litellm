"""Scoped requests on /v1/memory and the gateway's memory settings."""

from typing import Annotated, Final

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict

import litellm
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.memory.scoped import (
    Content,
    Fact,
    Forget,
    Memories,
    Refused,
    Remember,
    Search,
    Space,
    Update,
    for_caller,
)
from litellm.types.memory_management import LiteLLM_MemoryRow

router: Final = APIRouter(tags=["memory management"])


class MemorySettings(BaseModel, frozen=True):
    enabled: bool
    embedding_model: str | None
    s3_vector_index: str | None


class KnowledgeRow(LiteLLM_MemoryRow):
    model_config = ConfigDict(frozen=True)
    scope: str
    scope_id: str
    can_edit: bool


class KnowledgeList(BaseModel, frozen=True):
    memories: tuple[KnowledgeRow, ...]
    total: int
    spaces: tuple[Space, ...]


class EditKnowledge(BaseModel, frozen=True, extra="forbid"):
    content: Content


@router.get("/memory/settings")
async def memory_settings(auth: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]) -> MemorySettings:
    """Show the configured search model and vector index to a gateway administrator."""
    if auth.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(403, "Memory settings require a gateway administrator.")
    return MemorySettings(
        enabled=litellm.memory_v2_enabled,
        embedding_model=litellm.memory_embedding_model,
        s3_vector_index=litellm.memory_s3_vector_index,
    )


def store(auth: UserAPIKeyAuth) -> Memories:
    from litellm.proxy import proxy_server

    if not litellm.memory_v2_enabled:
        raise HTTPException(403, "Scoped memory is disabled. Enable memory_v2_enabled in litellm_settings.")
    if proxy_server.prisma_client is None:
        raise HTTPException(503, "Scoped memory requires a database.")
    return for_caller(proxy_server.prisma_client.writer_db, auth)


def require_legacy_access(request: Request) -> None:
    if getattr(request.state, "scoped_memory_only", False):
        raise HTTPException(403, "This credential can only access scoped memory.")


def _row(fact: Fact) -> KnowledgeRow:
    return KnowledgeRow(
        memory_id=fact.id,
        key=f"fact/{fact.id}",
        value=fact.content,
        scope=fact.scope,
        scope_id=fact.scope_id,
        can_edit=fact.can_edit,
        updated_at=fact.updated_at,
    )


async def search(auth: UserAPIKeyAuth, request: Search) -> KnowledgeList:
    page: Final = await store(auth).search(request)
    return KnowledgeList(memories=tuple(_row(fact) for fact in page.entries), total=page.total, spaces=page.spaces)


async def lookup(key: str, auth: UserAPIKeyAuth) -> KnowledgeRow | None:
    if not litellm.memory_v2_enabled or not key.startswith("fact/") or not auth.user_id:
        return None
    fact: Final = await store(auth).get(key.removeprefix("fact/"))
    return _row(fact) if fact else None


async def change(auth: UserAPIKeyAuth, request: Remember | Update | Forget) -> KnowledgeRow | None:
    memories: Final = store(auth)
    prepared: Final = await memories.prepare(request)
    if isinstance(prepared, Refused):
        raise HTTPException(403 if isinstance(request, Remember) else 404, prepared.error)
    if not await memories.commit(request, prepared):
        raise HTTPException(409, "Memory changed or access was revoked. Refresh and retry.")
    if isinstance(request, Forget):
        return None
    fact: Final = await memories.get(prepared.id)
    if fact is None:
        raise HTTPException(404, "Memory not found.")
    return _row(fact)
