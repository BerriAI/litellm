from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Final

from fastapi import HTTPException

import litellm
from litellm.proxy._types import CommonProxyErrors, InvitationNew, UserAPIKeyAuth

_FOREIGN_KEY_FAILURE: Final = "Foreign key constraint failed on the field"
_INVITER_FOREIGN_KEYS: Final = ("LiteLLM_InvitationLink_created_by_fkey", "LiteLLM_InvitationLink_updated_by_fkey")

if TYPE_CHECKING:
    from prisma.models import LiteLLM_InvitationLink

    from litellm.proxy.utils import PrismaClient


async def _insert_invitation(
    prisma_client: "PrismaClient", invitee: str, inviter: str, creates_inviter: bool, current_time: datetime
) -> "LiteLLM_InvitationLink":
    async with prisma_client.db.tx() as transaction:
        if creates_inviter:
            await transaction.litellm_usertable.upsert(
                where={"user_id": inviter}, data={"create": {"user_id": inviter}, "update": {}}
            )
        return await transaction.litellm_invitationlink.create(
            data={
                "user_id": invitee,
                "created_at": current_time,
                "expires_at": current_time + timedelta(days=7),
                "created_by": inviter,
                "updated_at": current_time,
                "updated_by": inviter,
            }
        )


async def _insert_invitation_after_any_concurrent_inviter_insert(
    prisma_client: "PrismaClient", invitee: str, inviter: str, creates_inviter: bool, current_time: datetime
) -> "LiteLLM_InvitationLink":
    from prisma.errors import UniqueViolationError

    try:
        return await _insert_invitation(prisma_client, invitee, inviter, creates_inviter, current_time)
    except UniqueViolationError:
        return await _insert_invitation(prisma_client, invitee, inviter, creates_inviter, current_time)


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
    try:
        return await _insert_invitation_after_any_concurrent_inviter_insert(
            prisma_client,
            data.user_id,
            inviter,
            inviter == litellm_proxy_admin_name,
            litellm.utils.get_utc_datetime(),
        )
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
