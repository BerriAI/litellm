import asyncio
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Final

from fastapi import HTTPException

import litellm
from litellm.proxy._types import CommonProxyErrors, InvitationNew, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.hooks.user_management_event_hooks import UserManagementEventHooks
from litellm.proxy.management_helpers.audit_logs import is_audit_logging_enabled, track_audit_task
from litellm.repositories.role_repository import may_invite_without_admin
from litellm.repositories.user_repository import UserRepository

_FOREIGN_KEY_FAILURE: Final = "Foreign key constraint failed on the field"
_INVITER_FOREIGN_KEYS: Final = ("LiteLLM_InvitationLink_created_by_fkey", "LiteLLM_InvitationLink_updated_by_fkey")

if TYPE_CHECKING:
    from prisma.models import LiteLLM_InvitationLink, LiteLLM_UserTable

    from litellm.proxy.db.prisma_client import PrismaTransaction
    from litellm.proxy.utils import PrismaClient


async def _create_user_if_missing(transaction: "PrismaTransaction", user_id: str) -> "LiteLLM_UserTable | None":
    if await transaction.litellm_usertable.find_unique(where={"user_id": user_id}) is not None:
        return None
    return await transaction.litellm_usertable.create(data={"user_id": user_id})


async def _insert_invitation(
    prisma_client: "PrismaClient",
    invitee: str,
    inviter: str,
    creates_inviter: bool,
    current_time: datetime,
    *,
    is_admin: bool,
) -> "tuple[LiteLLM_InvitationLink, LiteLLM_UserTable | None]":
    async with prisma_client.db.tx() as transaction:
        if not is_admin and not await may_invite_without_admin(transaction, invitee):
            raise HTTPException(status_code=403, detail={"error": "Only a proxy admin may invite a role holder."})
        created_inviter: Final = await _create_user_if_missing(transaction, inviter) if creates_inviter else None
        invitation: Final = await transaction.litellm_invitationlink.create(
            data={
                "user_id": invitee,
                "created_at": current_time,
                "expires_at": current_time + timedelta(days=7),
                "created_by": inviter,
                "updated_at": current_time,
                "updated_by": inviter,
            }
        )
        return invitation, created_inviter


async def _insert_invitation_after_any_concurrent_inviter_insert(
    prisma_client: "PrismaClient",
    invitee: str,
    inviter: str,
    creates_inviter: bool,
    current_time: datetime,
    *,
    is_admin: bool,
) -> "tuple[LiteLLM_InvitationLink, LiteLLM_UserTable | None]":
    from prisma.errors import UniqueViolationError

    try:
        return await _insert_invitation(
            prisma_client, invitee, inviter, creates_inviter, current_time, is_admin=is_admin
        )
    except UniqueViolationError:
        return await _insert_invitation(
            prisma_client, invitee, inviter, creates_inviter, current_time, is_admin=is_admin
        )


async def _missing_inviter_fits_seat_limit(prisma_client: "PrismaClient", inviter: str) -> bool:
    from litellm.proxy.proxy_server import (
        _license_check,  # pyright: ignore[reportPrivateUsage]  # same proxy license singleton /user/new reads
    )

    if _license_check.user_seat_limit() is None:
        return True
    users: Final = UserRepository(prisma_client, use_writer=True)
    if await users.find_by_id(inviter) is not None:
        return True
    return not _license_check.is_over_limit(total_users=await users.count_billable_users() + 1)


async def create_invitation_for_user(
    data: InvitationNew,
    user_api_key_dict: UserAPIKeyAuth,
):
    """
    Create an invitation for the user to onboard to LiteLLM Admin UI.
    """
    from litellm.proxy.proxy_server import litellm_proxy_admin_name, prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=400,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    inviter: Final = user_api_key_dict.user_id or litellm_proxy_admin_name
    creates_inviter: Final = inviter == litellm_proxy_admin_name
    if creates_inviter and not await _missing_inviter_fits_seat_limit(prisma_client, inviter):
        raise HTTPException(
            status_code=403,
            detail={
                "error": f"License is over limit. Inviting with the master key adds user id={inviter}, "
                "which needs a free seat. Please contact support@berri.ai to upgrade your license."
            },
        )
    try:
        invitation, created_inviter = await _insert_invitation_after_any_concurrent_inviter_insert(
            prisma_client,
            data.user_id,
            inviter,
            creates_inviter,
            litellm.utils.get_utc_datetime(),
            is_admin=user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN,
        )
    except HTTPException:
        raise
    except Exception as e:
        message: Final = str(e)
        if _FOREIGN_KEY_FAILURE in message and any(key in message for key in _INVITER_FOREIGN_KEYS):
            raise HTTPException(
                status_code=400,
                detail={
                    "error": f"Inviting user id={inviter} does not exist in 'LiteLLM_UserTable'. "
                    "Fix this by creating user via `/user/new`."
                },
            )
        if _FOREIGN_KEY_FAILURE in message:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "User id does not exist in 'LiteLLM_UserTable'. Fix this by creating user via `/user/new`."
                },
            )
        raise HTTPException(status_code=500, detail={"error": message})

    if created_inviter is not None and is_audit_logging_enabled():
        track_audit_task(
            asyncio.create_task(
                UserManagementEventHooks.create_internal_user_audit_log(
                    user_id=inviter,
                    action="created",
                    litellm_changed_by=user_api_key_dict.user_id,
                    user_api_key_dict=user_api_key_dict,
                    litellm_proxy_admin_name=litellm_proxy_admin_name,
                    after_value=created_inviter.model_dump_json(exclude_none=True),
                )
            )
        )
    return invitation
