from datetime import datetime, timedelta, timezone
from typing import Final, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict

from litellm.types.mcp_server.mcp_toolset import MCPToolset, MCPToolsetTool


class MCPManagementToolset(BaseModel):
    model_config = ConfigDict(frozen=True)

    toolset_id: str
    toolset_name: str
    description: str | None = None
    tools: tuple[MCPToolsetTool, ...] = ()


def management_toolset(toolset: MCPToolset) -> MCPManagementToolset:
    return MCPManagementToolset(
        toolset_id=toolset.toolset_id,
        toolset_name=toolset.toolset_name,
        description=toolset.description,
        tools=tuple(toolset.tools),
    )


class MCPManagementConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    origin: str | None = None
    allowed_tools: tuple[str, ...] = ()
    timeout: float | None = None
    rpm: int | None = None
    max_concurrent_requests: int | None = None


class MCPManagementHealth(BaseModel):
    model_config = ConfigDict(frozen=True)

    server_id: str
    status: Literal["healthy", "unhealthy", "reachable", "unknown", "stale"]
    last_health_check: datetime | None = None


class MCPManagementServer(BaseModel):
    model_config = ConfigDict(frozen=True)

    server_id: str
    server_name: str | None = None
    description: str | None = None
    transport: str
    source: Literal["database", "config"]
    approval_status: Literal["active", "approved", "pending_review", "rejected"]
    config: MCPManagementConfig | None = None


class MCPManagementSubmissions(BaseModel):
    model_config = ConfigDict(frozen=True)

    total: int
    pending_review: int
    rejected: int
    active: int = 0
    items: tuple[MCPManagementServer, ...]


def management_origin(url: str | None) -> str | None:
    if not url:
        return None
    try:
        parts: Final = urlsplit(url)
        host: Final = parts.hostname
        port: Final = parts.port
    except ValueError:
        return None
    if not host or parts.scheme not in ("http", "https"):
        return None
    hostname: Final = f"[{host}]" if ":" in host else host
    return f"{parts.scheme}://{hostname}{f':{port}' if port is not None else ''}"


def management_health(
    server_id: str, status: str | None, checked_at: datetime | None, *, now: datetime
) -> MCPManagementHealth:
    if checked_at is None:
        return MCPManagementHealth(server_id=server_id, status="unknown")
    normalized: Final = checked_at if checked_at.tzinfo is not None else checked_at.replace(tzinfo=timezone.utc)
    if now - normalized > timedelta(minutes=15):
        return MCPManagementHealth(server_id=server_id, status="stale", last_health_check=normalized)
    if status in ("healthy", "unhealthy", "reachable"):
        return MCPManagementHealth(server_id=server_id, status=status, last_health_check=normalized)
    return MCPManagementHealth(server_id=server_id, status="unknown", last_health_check=normalized)
