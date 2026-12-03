from typing import Annotated, Final

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, StrictBool

from litellm.integrations.lens.policy import LENS_USER_EXCLUDED, LENS_USER_OPTED_OUT
from litellm.integrations.lens.proxy.pages import dashboard_session, has_key_header, page_auth, same_origin
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.cache_invalidation_pubsub import evict_and_broadcast
from litellm.proxy.mcp_server.ui_session_utils import is_ui_session_credential
from litellm.proxy.ui_crud_endpoints.proxy_setting_endpoints import lens_self_opt_out_allowed
from litellm.repositories.user_repository import UserRepository
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.auth.user_roles import LitellmUserRoles

router: Final = APIRouter(tags=["Lens Privacy"])


class LensPrivacyPreference(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    opted_out: StrictBool


class LensPrivacyStatus(BaseModel):
    model_config = ConfigDict(frozen=True)

    opted_out: bool
    excluded: bool
    allow_lens_self_opt_out: bool


class LensExclusionPage(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_ids: tuple[str, ...]
    next_cursor: str | None


class LensExclusion(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str
    excluded: bool


async def _dashboard_user(request: Request) -> str:
    explicit_key: Final = has_key_header(request)
    auth: Final = await page_auth(request) if explicit_key else await dashboard_session(request)
    if auth is None or not auth.user_id:
        raise HTTPException(401, "A dashboard session is required.")
    if explicit_key and not is_ui_session_credential(auth):
        raise HTTPException(401, "A dashboard session is required.")
    if not explicit_key and request.method == "PATCH" and not same_origin(request):
        raise HTTPException(403, "A same-origin dashboard request is required.")
    return auth.user_id


def _proxy_admin(auth: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]) -> None:
    if auth.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(403, "Only proxy admins can manage Lens exclusions.")


async def _preference(user_id: str, opted_out: bool | None = None) -> LensPrivacyStatus:
    from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

    if prisma_client is None:
        raise HTTPException(503, "Database not connected.")
    can_edit: Final = await lens_self_opt_out_allowed(prisma_client)
    if opted_out is not None and not can_edit:
        raise HTTPException(403, "Lens self-service opt-out is disabled.")
    users: Final = UserRepository(prisma_client, use_writer=True)
    if opted_out is None:
        user: Final = await users.find_by_id(user_id)
        if user is None:
            raise HTTPException(404, "User not found.")
        metadata: Final = as_str_mapping(attribute_or_none(user, "metadata"))
        return LensPrivacyStatus(
            opted_out=metadata is not None and metadata.get(LENS_USER_OPTED_OUT) is True,
            excluded=metadata is not None and metadata.get(LENS_USER_EXCLUDED) is True,
            allow_lens_self_opt_out=can_edit,
        )
    saved: Final = await users.set_lens_privacy_flag(LENS_USER_OPTED_OUT, user_id, opted_out)
    if saved is None:
        raise HTTPException(404, "User not found.")
    await evict_and_broadcast(cache_keys=(user_id,), user_api_key_cache=user_api_key_cache)
    return LensPrivacyStatus(
        opted_out=opted_out,
        excluded=saved.get(LENS_USER_EXCLUDED) is True,
        allow_lens_self_opt_out=can_edit,
    )


@router.get("/lens/privacy/me")
async def get_lens_privacy(user_id: Annotated[str, Depends(_dashboard_user)]) -> LensPrivacyStatus:
    """Get the signed-in dashboard user's Lens collection preference and admin exclusion status."""
    return await _preference(user_id)


@router.patch("/lens/privacy/me")
async def update_lens_privacy(
    preference: LensPrivacyPreference, user_id: Annotated[str, Depends(_dashboard_user)]
) -> LensPrivacyStatus:
    """Change the signed-in dashboard user's Lens preference if self-service is enabled."""
    return await _preference(user_id, preference.opted_out)


@router.get("/lens/admin/privacy/exclusions", dependencies=[Depends(_proxy_admin)])
async def list_lens_exclusions(
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    cursor: Annotated[str | None, Query()] = None,
) -> LensExclusionPage:
    """List user IDs excluded from Lens by a proxy admin, ordered by user ID."""
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(503, "Database not connected.")
    users: Final = await UserRepository(prisma_client, use_writer=True).list_lens_exclusions(cursor, limit + 1)
    return LensExclusionPage(user_ids=users[:limit], next_cursor=users[limit - 1] if len(users) > limit else None)


async def _set_exclusion(user_id: str, excluded: bool) -> LensExclusion:
    from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

    if prisma_client is None:
        raise HTTPException(503, "Database not connected.")
    saved: Final = await UserRepository(prisma_client, use_writer=True).set_lens_privacy_flag(
        LENS_USER_EXCLUDED, user_id, excluded
    )
    if saved is None:
        raise HTTPException(404, "User not found.")
    await evict_and_broadcast(cache_keys=(user_id,), user_api_key_cache=user_api_key_cache)
    return LensExclusion(user_id=user_id, excluded=excluded)


@router.put("/lens/admin/privacy/exclusions/{user_id}", dependencies=[Depends(_proxy_admin)])
async def add_lens_exclusion(user_id: str) -> LensExclusion:
    """Exclude a user from future gateway Lens collection regardless of their key settings."""
    return await _set_exclusion(user_id, True)


@router.delete("/lens/admin/privacy/exclusions/{user_id}", dependencies=[Depends(_proxy_admin)])
async def remove_lens_exclusion(user_id: str) -> LensExclusion:
    """Remove an admin exclusion without changing the user's own Lens preference."""
    return await _set_exclusion(user_id, False)
