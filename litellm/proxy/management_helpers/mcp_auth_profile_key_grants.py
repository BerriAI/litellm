from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final
from uuid import uuid4

from fastapi import HTTPException, status
from typing_extensions import assert_never

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.models.object_permission import LiteLLM_ObjectPermissionTable, StoredProfileGrantError
from litellm.proxy._types import CommonProxyErrors
from litellm.proxy.management_helpers.mcp_auth_profile_grant_requests import requested_grants
from litellm.proxy.management_helpers.mcp_auth_profile_grants import (
    AmbiguousProfile,
    GrantError,
    TooManyGrants,
    UnknownProfile,
    UnknownServer,
    UnreachableServer,
    describe_grant_error,
)
from litellm.proxy.management_helpers.object_permission_utils import new_permission_row, validated_new_permission
from litellm.repositories.mcp_auth_profile_grant_repository import (
    GRANT_LOCK_WAIT,
    GRANT_TX_MARGIN,
    GrantPermissionChanged,
    GrantsWritten,
    NewOwner,
    NothingWritten,
    OwnerMissing,
    PermissionGrantWrite,
    bounded_lock_wait,
    is_lock_contention,
    write_grants_in,
)
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.management_endpoints.key_requests import GenerateKeyRequest

if TYPE_CHECKING:
    from prisma import models as prisma_models

    from litellm.proxy.db.prisma_client import PrismaTransaction
    from litellm.proxy.utils import KeyWriter, PrismaClient

GRANT_LOCK_BUSY: Final = "Another request is changing this MCP server. Retry in a few seconds."
DUPLICATE_KEY: Final = "A key with this value already exists."


def requested_new_key_grants(data: GenerateKeyRequest, caller: UserAPIKeyAuth) -> Mapping[str, str] | None:
    grants: Final = requested_grants(data.object_permission, caller)
    if not grants:
        return None
    written_elsewhere: Final = {
        "soft_budget": data.soft_budget,
        "project_id": data.project_id,
        "access_group_ids": data.access_group_ids,
    }
    if (field := next((name for name, value in written_elsewhere.items() if value is not None), None)) is not None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": f"mcp_auth_profiles cannot be set together with {field} yet."},
        )
    return grants


async def granted_key_writer(
    prisma_client: "PrismaClient | None",
    grants: Mapping[str, str],
    permission: object,
    *,
    team_id: str | None,
    org_id: str | None,
    user_id: str | None,
    agent_id: str | None,
) -> "KeyWriter":
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    if prisma_client is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )
    fields: Final = await validated_new_permission(as_str_mapping(permission) or {}, prisma_client)
    object_permission_id: Final = str(uuid4())
    reach: Final = await MCPRequestHandler.grant_reach(
        LiteLLM_ObjectPermissionTable.model_validate({**fields, "object_permission_id": object_permission_id}),
        team_id=team_id,
        org_id=org_id,
        user_id=user_id,
        agent_id=agent_id,
    )
    intent: Final = PermissionGrantWrite(
        permission=new_permission_row(fields),
        grants=grants,
        reachable=reach,
        config_profiles={
            server_id: server.additional_auth or ()
            for server_id, server in global_mcp_server_manager.config_mcp_servers.items()
        },
    )
    return _GrantedKeyWriter(prisma_client, intent, NewOwner(object_permission_id))


class _LockContended(Exception):
    pass


@asynccontextmanager
async def grant_transaction(prisma_client: "PrismaClient") -> AsyncGenerator["PrismaTransaction"]:
    try:
        async with prisma_client.writer_db.tx(timeout=GRANT_LOCK_WAIT + GRANT_TX_MARGIN) as tx:
            await bounded_lock_wait(tx, GRANT_LOCK_WAIT)
            yield tx
    except Exception as error:
        if not is_lock_contention(error):
            raise
        verbose_proxy_logger.info("MCP auth profile grant write lock contended: %s", type(error).__name__)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail={"error": GRANT_LOCK_BUSY}
        ) from _LockContended()  # the driver's own lock timeout reads as a database outage to an error chain walk


@dataclass(frozen=True, slots=True)
class _GrantedKeyWriter:
    prisma_client: "PrismaClient"
    intent: PermissionGrantWrite
    owner: NewOwner

    async def __call__(self, data: Mapping[str, object]) -> "prisma_models.LiteLLM_VerificationToken":
        from prisma.errors import UniqueViolationError

        try:
            async with grant_transaction(self.prisma_client) as tx:
                written: Final = await write_grants_in(tx, self.intent, self.owner)
                return await tx.litellm_verificationtoken.create(
                    data={**data, "object_permission_id": _written_permission_id(written)},
                    include={"litellm_budget_table": True},
                )
        except UniqueViolationError as error:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail={"error": DUPLICATE_KEY}) from error


def _written_permission_id(
    written: GrantsWritten
    | NothingWritten
    | GrantError
    | StoredProfileGrantError
    | OwnerMissing
    | GrantPermissionChanged,
) -> str:
    match written:
        case GrantsWritten(object_permission_id=object_permission_id):
            return object_permission_id
        case TooManyGrants() | UnreachableServer() | UnknownServer() | UnknownProfile() | AmbiguousProfile():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail={"error": describe_grant_error(written)}
            )
        case NothingWritten() | OwnerMissing() | GrantPermissionChanged() | StoredProfileGrantError():
            raise AssertionError(f"a new key's grant write returned {type(written).__name__}")
        case _:
            assert_never(written)
