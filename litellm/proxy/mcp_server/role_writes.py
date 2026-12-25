"""What a role may do to an MCP server: the stored row the decision is made on, and what the save must still pass."""

from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import chain
from typing import TYPE_CHECKING, Final

from fastapi import HTTPException, status
from pydantic import TypeAdapter, ValidationError

import litellm
from litellm.models.mcp_server import LiteLLM_MCPServerTable
from litellm.proxy._types import (
    LitellmUserRoles,
    MCPApprovalStatus,
    NewMCPServerRequest,
    UpdateMCPServerRequest,
    UserAPIKeyAuth,
)
from litellm.proxy.management.roles.authorize import held, require
from litellm.proxy.management.roles.permissions import NeedsPermissions, NeedsProxyAdmin, Permission
from litellm.proxy.mcp_server.db import (
    changed_meanwhile,
    get_mcp_server,
    mcp_identifier_is_granted,
    readable_mcp_server,
    saved_server_names,
    servers_with_accounts,
)
from litellm.proxy.mcp_server.oauth_utils import strip_admin_oauth_url_trust
from litellm.proxy.mcp_server.role_view import submission_shown
from litellm.proxy.mcp_server.role_write_rules import (
    EDIT_PERMISSION,
    SERVER_MANAGED,
    add_needs,
    beyond_any_role,
    connects,
    edit_needs,
    gateway_only,
    info_needs,
    not_text,
    role_may_approve,
    written_as,
)
from litellm.proxy.mcp_server.utils import (
    compute_short_server_prefix,
    header_keys_for_identifier,
    iter_known_server_prefixes,
)
from litellm.types.mcp_server.mcp_server_manager import resolve_test_oauth2_flow

if TYPE_CHECKING:
    from prisma import Prisma
    from prisma import models as prisma_db_models

    from litellm.proxy.utils import PrismaClient

_TIME: Final = TypeAdapter(datetime)
# Deciding takes the time the submission was last changed, which only reading it gives.
_DECIDES: Final = NeedsPermissions(frozenset({Permission.MCP_SUBMISSION_READ, Permission.MCP_SUBMISSION_DECIDE}))


@dataclass(frozen=True, slots=True)
class RoleEdit:
    stored: LiteLLM_MCPServerTable  # the row the decision is made on; the save must still find it
    writes: bool  # False when nothing sent differs from what the caller read
    payload: UpdateMCPServerRequest  # what to save: the caller's changes over what is stored
    check: Callable[[LiteLLM_MCPServerTable, LiteLLM_MCPServerTable], None]


def _check_info(caller: UserAPIKeyAuth, changes: Mapping[str, object]) -> None:
    """403 or 400 for changes to ``mcp_info`` that no role, or not these roles, may make."""
    if changes:
        require(caller, info_needs(frozenset(changes)))
    _refuse_non_text(changes)


def _refuse_non_text(info: Mapping[str, object]) -> None:
    wrong: Final = not_text(info)
    if wrong:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": f"mcp_info.{', mcp_info.'.join(wrong)} must be text or null."},
        )


async def prepare_role_edit(
    prisma_client: "PrismaClient",
    payload: UpdateMCPServerRequest,
    fields: frozenset[str],
    caller: UserAPIKeyAuth,
    read: Callable[[LiteLLM_MCPServerTable], Awaitable[Mapping[str, object]]],
) -> RoleEdit | None:
    """None when no role is involved, so the caller applies today's rule.

    ``read`` gives the ``mcp_info`` a GET shows this caller. A key sent back as read is not a change.
    """
    if caller.user_role == LitellmUserRoles.PROXY_ADMIN or held(caller).isdisjoint(EDIT_PERMISSION.values()):
        return None
    sent_info: Final = strip_admin_oauth_url_trust(payload.mcp_info) or {}
    # Names alone decide these, before anything stored is read, so no answer says anything about a stored value.
    admins_only: Final = sorted(fields - SERVER_MANAGED - {"mcp_info"} - EDIT_PERMISSION.keys())
    if admins_only:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"error": f"Only a proxy admin can change {', '.join(admins_only)}. No role includes it."},
        )
    by_name: Final = frozenset(EDIT_PERMISSION[name] for name in fields & EDIT_PERMISSION.keys())
    if by_name:
        require(caller, NeedsPermissions(by_name))
    stored: Final = await get_mcp_server(prisma_client, payload.server_id, use_writer=True)
    if stored is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": f"MCP Server not found, passed server_id={payload.server_id}"},
        )
    clears_info: Final = "mcp_info" in fields and payload.mcp_info is None
    if clears_info or stored.approval_status not in (None, "active", "approved"):
        require(caller, NeedsProxyAdmin())
    if stored.updated_at is None:
        raise changed_meanwhile()
    shown: Final[Mapping[str, object]] = await read(stored) if sent_info else {}
    changes: Final = {
        key: value for key, value in sent_info.items() if written_as(shown, key) != written_as(sent_info, key)
    }
    _check_info(caller, changes)
    # Read after the row, so accounts saved from here on move updated_at and the save is refused.
    has_accounts: Final = connects(fields, frozenset(changes)) and bool(
        await servers_with_accounts(prisma_client.writer_db, (stored.server_id,))
    )

    def judge(before: LiteLLM_MCPServerTable, after: LiteLLM_MCPServerTable) -> None:
        needs: Final = edit_needs(
            fields, stored=before, merged=after, sent=frozenset(changes), has_accounts=has_accounts
        )
        if needs is not None:
            require(caller, needs)

    judge(stored, stored)
    merged: Final = (
        payload.model_copy(update={"mcp_info": {**(stored.mcp_info or {}), **changes}})
        if "mcp_info" in fields
        else payload
    )

    def check(before: LiteLLM_MCPServerTable, after: LiteLLM_MCPServerTable) -> None:
        # A save that landed since the read would otherwise look like this caller undoing it.
        if before.updated_at != stored.updated_at:
            raise changed_meanwhile()
        judge(before, after)

    return RoleEdit(
        stored=stored,
        writes=bool(changes) or not fields <= SERVER_MANAGED | {"mcp_info"},
        payload=merged,
        check=check,
    )


def submission_changed() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail={"error": "This submission was changed or decided already. Reload it and try again."},
    )


def _saw(seen: str | None, stored: datetime | None) -> bool:
    try:
        return seen is not None and stored is not None and _TIME.validate_python(seen) == stored
    except ValidationError:
        return False


async def _name_is_claimed(prisma_client: "PrismaClient", names: Sequence[str], *, deciding: str = "") -> bool:
    """Whether a server taking one of ``names`` would be reached by what is meant for something else. ``deciding`` is
    the id of the saved server the names are already on.
    """
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    # Saved servers are read from the database: this worker may not have loaded the latest save or delete. A waiting or
    # rejected one counts too, as a proxy admin can put it in service without this check.
    stored: Final = await saved_server_names(prisma_client, leaving_out=deciding)
    saved: Final = (
        (
            server.server_id,
            server.alias,
            server.server_name,
            # A row saved with an empty id has no prefix to take.
            *((compute_short_server_prefix(server.server_id),) if server.server_id else ()),
            *(server.mcp_access_groups or ()),
        )
        for server in stored
    )
    loaded: Final = global_mcp_server_manager.registry
    configured: Final = (
        (
            server.server_id,
            server.name,
            server.alias,
            server.server_name,
            *iter_known_server_prefixes(server),
            *(server.access_groups or ()),
        )
        for server in global_mcp_server_manager.get_registry().values()
        if server.server_id not in loaded
    )
    # A prefix that collided was hashed again when this worker loaded the server.
    rehashed: Final = tuple(loaded[row.server_id].short_prefix for row in stored if row.server_id in loaded)
    public: Final = litellm.public_mcp_servers or ()
    keys: Final = tuple(
        chain.from_iterable(
            header_keys_for_identifier(name) for name in chain(public, rehashed, *configured, *saved) if name
        )
    )
    # An ``x-mcp-<name>-<header>`` credential header is read as naming what comes before the first "-".
    live: Final = frozenset(chain(keys, (key.split("-", 1)[0] for key in keys)))
    asked: Final = chain.from_iterable(map(header_keys_for_identifier, names))
    # A grant matches an exact id or name, so the database is asked for these as written.
    return not live.isdisjoint(asked) or await mcp_identifier_is_granted(prisma_client, names)


def _refuse_own_submission(submitted: LiteLLM_MCPServerTable, caller: UserAPIKeyAuth) -> None:
    # Nobody decides their own submission, and an unknown submitter could be the reviewer.
    if submitted.submitted_by is None or submitted.submitted_by == caller.user_id:
        require(caller, NeedsProxyAdmin())


async def check_role_decides(
    prisma_client: "PrismaClient",
    submitted: LiteLLM_MCPServerTable,
    caller: UserAPIKeyAuth,
    *,
    approving: bool,
    seen_updated_at: str | None,
) -> None:
    """Refuses a decision a role holder may not make on this row. The write must still find the row unchanged."""
    require(caller, _DECIDES)
    _refuse_own_submission(submitted, caller)
    if submitted.approval_status != MCPApprovalStatus.pending_review or not _saw(seen_updated_at, submitted.updated_at):
        raise submission_changed()
    if not approving:
        return
    names: Final = tuple(filter(None, (submitted.server_id, submitted.server_name, submitted.alias)))
    plain: Final = role_may_approve(submitted, submission_shown(submitted, held(caller)))
    # Read after the row, so accounts saved from here on move updated_at and the approval answers 409.
    accounts: Final = await servers_with_accounts(prisma_client.writer_db, (submitted.server_id,))
    if not plain or accounts or await _name_is_claimed(prisma_client, names, deciding=submitted.server_id):
        require(caller, NeedsProxyAdmin())
    _refuse_non_text(submitted.mcp_info or {})


def check_role_deletes(deleted: "prisma_db_models.LiteLLM_MCPServerTable", caller: UserAPIKeyAuth) -> None:
    """Call it on the transaction that deletes the row, so a refusal keeps the server and its grants."""
    if caller.user_role == LitellmUserRoles.PROXY_ADMIN:
        return
    server: Final = readable_mcp_server(deleted)
    if server is None or gateway_only(server):
        require(caller, NeedsProxyAdmin())
    elif server.approval_status == MCPApprovalStatus.pending_review:
        # Deleting a waiting submission turns it down, so it takes what rejecting it does.
        _refuse_own_submission(server, caller)
        require(caller, _DECIDES)


async def check_role_adds(
    prisma_client: "PrismaClient", servers: Iterable[NewMCPServerRequest], caller: UserAPIKeyAuth
) -> None:
    """Every server an add or import would create is checked before the first one is, so a refusal creates nothing."""
    if caller.user_role == LitellmUserRoles.PROXY_ADMIN:
        return
    wanted: Final = tuple(servers)
    for server in wanted:
        # Grants outlive the server they were written for, so only a proxy admin picks an id.
        if server.server_id is not None:
            require(caller, NeedsProxyAdmin())
        require(caller, add_needs(server))
        _refuse_non_text(server.mcp_info or {})
    # One lookup for all of them, as it reads every grant.
    named: Final = chain.from_iterable((server.server_name, server.alias) for server in wanted)
    names: Final = tuple(filter(None, named))
    if names and await _name_is_claimed(prisma_client, names):
        require(caller, NeedsProxyAdmin())


def check_role_tests(server: NewMCPServerRequest, caller: UserAPIKeyAuth) -> None:
    """Refuses a test a role holder may not run. Call it before anything is contacted."""
    # A test under a saved server's id sends its stored secrets to whatever the request describes.
    if caller.user_role == LitellmUserRoles.PROXY_ADMIN:
        return
    credentials: Final = server.credentials or {}
    flow: Final = resolve_test_oauth2_flow(
        oauth2_flow=server.oauth2_flow,
        token_url=server.token_url,
        client_id=credentials.get("client_id"),
        client_secret=credentials.get("client_secret"),
    )
    # A test can sign in as the gateway where the saved server would not, as it ignores ``authorization_url``.
    if server.server_id or flow == "client_credentials" or beyond_any_role(server):
        require(caller, NeedsProxyAdmin())


async def check_role_deletes_accounts(server_id: str, caller: UserAPIKeyAuth, tx: "Prisma") -> None:
    """Call it on the delete transaction, after the row is locked. The deleted row does not say it had accounts."""
    if await servers_with_accounts(tx, (server_id,)):
        require(caller, NeedsProxyAdmin())
