from collections.abc import Iterable
from typing import Annotated, Final, TypeAlias

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import forget_missing_user
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.redis.stores.auth_cache import AuthObject
from litellm.repositories.user_repository import UserRepository

router: Final = APIRouter(prefix="/user/identity", tags=["Internal User management"])


def _admin(identity: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]) -> str:
    if identity.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(status_code=403, detail="Only proxy admins can link user identities.")
    return identity.user_id or "proxy_admin"


_Admin: TypeAlias = Annotated[str, Depends(_admin)]


class IdentityLink(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    user_id: str
    identity: str


class IdentityUnlink(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    identity: str


class UserIdentities(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str
    identities: tuple[str, ...]


def _users() -> UserRepository:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=503, detail="The user database is unavailable.")
    return UserRepository(prisma_client)


async def _forget(identities: Iterable[str]) -> None:
    from litellm.proxy.common_utils.cache_invalidation_pubsub import evict_and_broadcast
    from litellm.proxy.proxy_server import user_api_key_cache

    forgotten: Final = tuple(identities)
    for identity in forgotten:
        forget_missing_user(identity)
    await evict_and_broadcast(tuple(AuthObject.user(identity).key for identity in forgotten), user_api_key_cache)


async def _refusal(users: UserRepository, link: IdentityLink) -> HTTPException | None:
    owner: Final = await users.identity_owner(link.identity)
    if owner == link.user_id:
        return None
    if owner is not None:
        return HTTPException(status_code=409, detail=f"Identity {link.identity} is already linked to user {owner}.")
    if await users.find_by_id(link.user_id) is None:
        return HTTPException(status_code=404, detail=f"User {link.user_id} not found.")
    return HTTPException(
        status_code=409,
        detail=f"A user with id {link.identity} already exists. Delete that user before linking its id.",
    )


@router.post("/link")
async def link_identity(data: IdentityLink, actor: _Admin) -> UserIdentities:
    """Resolve requests authenticated as `identity` to the existing user `user_id`, sharing its budget and spend."""
    if data.identity == data.user_id:
        raise HTTPException(status_code=400, detail="A user's own id is not a separate identity.")
    users: Final = _users()
    if not await users.link_identity(data.identity, data.user_id, created_by=actor):
        refusal: Final = await _refusal(users, data)
        if refusal is not None:
            raise refusal
    await _forget((data.identity,))
    return UserIdentities(user_id=data.user_id, identities=await users.identities(data.user_id))


@router.post("/unlink")
async def unlink_identity(data: IdentityUnlink, _actor: _Admin) -> UserIdentities:
    """Stop resolving `identity` to the user it is linked to."""
    users: Final = _users()
    owner: Final = await users.unlink_identity(data.identity)
    if owner is None:
        raise HTTPException(status_code=404, detail=f"Identity {data.identity} is not linked to a user.")
    await _forget((data.identity,))
    return UserIdentities(user_id=owner, identities=await users.identities(owner))


@router.get("/list")
async def list_identities(user_id: str, _actor: _Admin) -> UserIdentities:
    """The identities linked to `user_id`."""
    return UserIdentities(user_id=user_id, identities=await _users().identities(user_id))
