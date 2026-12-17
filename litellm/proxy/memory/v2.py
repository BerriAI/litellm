"""Memory v2 and the native Knowledge tools share one scoped store."""

from typing import Annotated, Final, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

import litellm
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.memory.scoped import (
    Change,
    Content,
    Fact,
    Forget,
    Identifier,
    Memories,
    Page,
    Refused,
    Remember,
    Search,
    Update,
    for_caller,
)

router: Final = APIRouter(prefix="/v2/memory", tags=["memory management"])


class MemorySettings(BaseModel, frozen=True):
    version: Literal[2] = 2
    embedding_model: str | None
    s3_vector_index: str | None


class EditMemory(BaseModel, frozen=True, extra="forbid"):
    content: Content


def _store(auth: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]) -> Memories:
    from litellm.proxy import proxy_server

    client: Final = proxy_server.prisma_client
    if client is None:
        raise HTTPException(503, "Memory v2 requires a database.")
    return for_caller(client.writer_db, auth)


async def _change(store: Memories, request: Remember | Update | Forget) -> Change:
    change: Final = await store.prepare(request)
    if isinstance(change, Refused):
        raise HTTPException(403 if isinstance(request, Remember) else 404, change.error)
    if not await store.commit(request, change):
        raise HTTPException(409, "Knowledge changed or access was revoked. Refresh and retry.")
    return change


@router.get("/settings")
async def memory_settings(auth: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]) -> MemorySettings:
    """Show the configured embedding deployment and vector index to a gateway administrator."""
    if auth.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(403, "Memory settings require a gateway administrator.")
    return MemorySettings(
        embedding_model=litellm.memory_embedding_model, s3_vector_index=litellm.memory_s3_vector_index
    )


@router.post("", status_code=201)
async def save_knowledge(body: Remember, store: Annotated[Memories, Depends(_store)]) -> Change:
    """Save a fact privately unless the caller explicitly selects a team or organization."""
    return await _change(store, body)


@router.get("")
async def search_knowledge(request: Annotated[Search, Query()], store: Annotated[Memories, Depends(_store)]) -> Page:
    """Search visible facts, or omit query to list recent facts and available scopes."""
    return await store.search(request)


@router.get("/{memory_id}")
async def get_knowledge(memory_id: Identifier, store: Annotated[Memories, Depends(_store)]) -> Fact:
    """Read one fact if its audience still includes the caller."""
    fact: Final = await store.get(memory_id)
    if fact is None:
        raise HTTPException(404, "Knowledge not found.")
    return fact


@router.patch("/{memory_id}")
async def update_knowledge(
    memory_id: Identifier, body: EditMemory, store: Annotated[Memories, Depends(_store)]
) -> Change:
    """Correct a fact without changing its audience."""
    return await _change(store, Update(id=memory_id, content=body.content))


@router.delete("/{memory_id}")
async def delete_knowledge(memory_id: Identifier, store: Annotated[Memories, Depends(_store)]) -> Change:
    """Remove a fact as its author or a current administrator of its scope."""
    return await _change(store, Forget(id=memory_id))
