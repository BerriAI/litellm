from functools import lru_cache
from typing import TYPE_CHECKING, Annotated, Final, TypeAlias

from fastapi import APIRouter, Depends, HTTPException, Query

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.mcp_server.access_request_models import (
    CreateMCPAccessRequestBody,
    MCPAccessRequestListResponse,
    MCPAccessRequestRecord,
    MCPAccessRequestStatus,
    MCPCatalogResponse,
    ReviewMCPAccessRequestBody,
)
from litellm.proxy.mcp_server.access_request_service import MCPAccessRequestService
from litellm.proxy.utils import PrismaClient

if TYPE_CHECKING:
    from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager

router: Final = APIRouter(prefix="/v1/mcp", tags=["MCP"])
Caller: TypeAlias = Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]


def _get_database() -> PrismaClient:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=503, detail="MCP access requests require a database.")
    return prisma_client


@lru_cache(maxsize=1)
def _service_for_manager(manager: "MCPServerManager") -> MCPAccessRequestService:
    return MCPAccessRequestService(manager)


async def _get_service() -> MCPAccessRequestService:
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    return _service_for_manager(global_mcp_server_manager)


Database: TypeAlias = Annotated[PrismaClient, Depends(_get_database)]
Service: TypeAlias = Annotated[MCPAccessRequestService, Depends(_get_service)]


@router.get("/catalog", response_model=MCPCatalogResponse)
async def list_mcp_catalog(
    caller: Caller,
    db: Database,
    service: Service,
    team_id: Annotated[str | None, Query(min_length=1, max_length=256)] = None,
    search: Annotated[str | None, Query(max_length=256)] = None,
    only_ungranted: bool = False,
) -> MCPCatalogResponse:
    """List opted-in MCP servers and their access status without granting tool access."""
    return await service.list_catalog(caller, db, team_id, search, only_ungranted)


@router.post("/access_requests", response_model=MCPAccessRequestRecord, status_code=201)
async def create_mcp_access_request(
    body: CreateMCPAccessRequestBody, caller: Caller, db: Database, service: Service
) -> MCPAccessRequestRecord:
    """Request access to a discoverable MCP server for yourself or a team you administer."""
    return await service.create_request(caller, db, body)


@router.get("/access_requests", response_model=MCPAccessRequestListResponse)
async def list_mcp_access_requests(
    caller: Caller,
    db: Database,
    service: Service,
    status: MCPAccessRequestStatus | None = None,
    team_id: Annotated[str | None, Query(min_length=1, max_length=256)] = None,
    server_id: Annotated[str | None, Query(min_length=1, max_length=256)] = None,
) -> MCPAccessRequestListResponse:
    """List the requests the caller submitted, owns, or can see through team membership."""
    return await service.list_requests(caller, db, status, team_id, server_id)


@router.post("/access_requests/{request_id}/approve", response_model=MCPAccessRequestRecord)
async def approve_mcp_access_request(
    request_id: str, body: ReviewMCPAccessRequestBody, caller: Caller, db: Database, service: Service
) -> MCPAccessRequestRecord:
    """Approve a pending request and grant the target user or team access to the MCP server."""
    from litellm.proxy.proxy_server import proxy_logging_obj, user_api_key_cache

    return await service.approve_request(caller, db, request_id, body, user_api_key_cache, proxy_logging_obj)


@router.post("/access_requests/{request_id}/deny", response_model=MCPAccessRequestRecord)
async def deny_mcp_access_request(
    request_id: str, body: ReviewMCPAccessRequestBody, caller: Caller, db: Database, service: Service
) -> MCPAccessRequestRecord:
    """Deny a pending request without changing any grants."""
    return await service.deny_request(caller, db, request_id, body)
