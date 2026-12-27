import asyncio
from datetime import datetime, timedelta, timezone
from functools import partial
from typing import TYPE_CHECKING, Final

from fastapi import HTTPException

import litellm
from litellm.proxy._types import CommonProxyErrors, InvitationModel, InvitationNew, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.hooks.user_management_event_hooks import UserManagementEventHooks
from litellm.proxy.management.roles.feature_flag import roles_enabled
from litellm.proxy.management_helpers.audit_logs import is_audit_logging_enabled, track_audit_task
from litellm.repositories import rows as database_rows
from litellm.repositories import transactions
from litellm.repositories.role_repository import may_invite_without_admin
from litellm.repositories.user_repository import UserRepository

_FOREIGN_KEY_FAILURE: Final = "Foreign key constraint failed on the field"
_INVITER_FOREIGN_KEYS: Final = ("LiteLLM_InvitationLink_created_by_fkey", "LiteLLM_InvitationLink_updated_by_fkey")

if TYPE_CHECKING:
    from prisma.models import LiteLLM_InvitationLink, LiteLLM_UserTable

    from litellm.proxy.utils import PrismaClient


async def _create_user_if_missing(
    transaction: transactions.QueryTransaction, user_id: str
) -> "LiteLLM_UserTable | None":
    if await database_rows.UserRowsRepository(transaction).record_by_user_id(user_id) is not None:
        return None
    return await database_rows.UserRowsRepository(transaction).insert_inviter({"user_id": user_id})


async def _insert_invitation(
    prisma_client: "PrismaClient",
    invitee: str,
    inviter: str,
    creates_inviter: bool,
    current_time: datetime,
    guards_role_holders: bool,
    reuses_newest: bool,
) -> "tuple[LiteLLM_InvitationLink, LiteLLM_UserTable | None]":
    async with transactions.transaction(prisma_client) as transaction:
        # Roles come from a proxy admin, and so does the sign-up link of someone who holds one.
        if guards_role_holders and not await may_invite_without_admin(transaction, invitee):
            raise HTTPException(status_code=403, detail={"error": "Only a proxy admin may invite a role holder."})
        newest: Final = (
            await database_rows.InvitationLinkRowsRepository(transaction).first_record_by_user_id_by_created_at_desc(
                invitee
            )
            if reuses_newest
            else None
        )
        if newest is not None:
            return newest, None
        created_inviter: Final = await _create_user_if_missing(transaction, inviter) if creates_inviter else None
        invitation: Final = await database_rows.InvitationLinkRowsRepository(transaction).insert_invitation(
            {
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
    guards_role_holders: bool,
    reuses_newest: bool,
) -> "tuple[LiteLLM_InvitationLink, LiteLLM_UserTable | None]":

    insert: Final = partial(
        _insert_invitation,
        prisma_client,
        invitee,
        inviter,
        creates_inviter,
        current_time,
        guards_role_holders,
        reuses_newest,
    )
    try:
        return await insert()
    except transactions.QueryFailure as failure:
        if failure.sqlstate != "23505":
            raise
        return await insert()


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
    reuses_newest: bool = False,
):
    """
    Create an invitation for the user to onboard to LiteLLM Admin UI.

    ``reuses_newest`` returns the user's newest invitation instead, read under the same lock as the role check.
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
            roles_enabled() and user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN,
            reuses_newest,
        )
    except HTTPException:
        raise
    except Exception as e:
        message: Final = str(e)
        foreign_key: Final = (
            e.sqlstate == "23503" if isinstance(e, transactions.QueryFailure) else _FOREIGN_KEY_FAILURE in message
        )
        if foreign_key and (
            e.constraint in _INVITER_FOREIGN_KEYS
            if isinstance(e, transactions.QueryFailure)
            else any(key in message for key in _INVITER_FOREIGN_KEYS)
        ):
            raise HTTPException(
                status_code=400,
                detail={
                    "error": f"Inviting user id={inviter} does not exist in 'LiteLLM_UserTable'. "
                    "Fix this by creating user via `/user/new`."
                },
            )
        if foreign_key:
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


def _is_open(invitation: "InvitationModel | LiteLLM_InvitationLink") -> bool:
    expires_at: Final = invitation.expires_at
    if expires_at.tzinfo is None:
        return not invitation.is_accepted and expires_at > datetime.now(timezone.utc).replace(tzinfo=None)
    return not invitation.is_accepted and expires_at > datetime.now(timezone.utc)


async def welcome_mail_invitation(
    invitee: str,
    invited_by_proxy_admin: str | None,
    latest: "InvitationModel | LiteLLM_InvitationLink | None",
) -> "InvitationModel | LiteLLM_InvitationLink":
    """The invitation a welcome or sign-up mail links to. ``latest`` is the invitee's newest one, if the caller saw one.

    With roles on, a proxy admin's mail reuses it only while it is open. Anyone else's mail reads the newest one
    again, together with the role check, and is refused for a role holder.
    """
    request: Final = InvitationNew(user_id=invitee)
    as_the_invitee: Final = UserAPIKeyAuth(user_id=invitee)
    if not roles_enabled():
        if latest is not None:
            return latest
        return await create_invitation_for_user(data=request, user_api_key_dict=as_the_invitee)
    if invited_by_proxy_admin is None:
        return await create_invitation_for_user(data=request, user_api_key_dict=as_the_invitee, reuses_newest=True)
    if latest is not None and _is_open(latest):
        return latest
    return await create_invitation_for_user(
        data=request, user_api_key_dict=await _invitation_maker(invited_by_proxy_admin)
    )


async def _invitation_maker(proxy_admin: str) -> UserAPIKeyAuth:
    """Made in the admin's name, so that giving the invitee a role later leaves the link working."""
    from litellm.proxy.proxy_server import prisma_client

    has_row: Final = (
        prisma_client is not None
        and await UserRepository(prisma_client, use_writer=True).find_by_id(proxy_admin) is not None
    )
    # An admin without a user row cannot be recorded, so the invitation is made as the master key makes one.
    return UserAPIKeyAuth(user_id=proxy_admin if has_row else None, user_role=LitellmUserRoles.PROXY_ADMIN)
