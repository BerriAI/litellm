"""Gets a server that was just installed its OAuth client, so any app can start sign-in on it."""

import asyncio
from collections.abc import Sequence
from typing import Final

from fastapi import HTTPException, Request

from litellm._logging import verbose_proxy_logger
from litellm.proxy.management_endpoints.mcp_connector_import import MCPConnectorImportResult
from litellm.proxy.mcp_server.db import get_mcp_server
from litellm.proxy.mcp_server.discoverable_endpoints import register_client_with_server
from litellm.proxy.mcp_server.mcp_catalog import load_mcp_catalog, registers_its_own_client
from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
from litellm.proxy.mcp_server.oauth_utils import configured_proxy_base_url, get_cimd_client_id
from litellm.proxy.utils import get_prisma_client_or_throw

_DEADLINE_SECONDS: Final = 20

_NO_PUBLIC_URL: Final = "PROXY_BASE_URL isn't set. Once it's set to this gateway's public URL, you can register."
_TOO_SLOW: Final = "The vendor took too long to answer. Retry in a moment."
_FAILED: Final = "Could not register with the vendor. Retry in a moment."
_NO_CLIENT: Final = "The vendor did not give LiteLLM an OAuth client. Retry, or add a client ID with the server form."


async def register_installed_clients(
    request: Request, imported: Sequence[MCPConnectorImportResult]
) -> tuple[tuple[str, str], ...]:
    """Register an OAuth client for each installed server whose vendor registers clients.

    They run side by side under one deadline and never replace a stored client. Never raises for a vendor or save
    failure: the name and reason of each server left without a usable client are returned."""
    self_registering: Final = frozenset(
        preset["name"] for preset in load_mcp_catalog()["servers"] if registers_its_own_client(preset)
    )
    waiting: Final = tuple(entry for entry in imported if entry.name in self_registering)
    reasons: Final = await asyncio.gather(*(_why_unregistered(request, entry.server_id) for entry in waiting))
    return tuple((entry.name, why) for entry, why in zip(waiting, reasons) if why is not None)


async def _why_unregistered(request: Request, server_id: str) -> str | None:
    """Decided by what is stored, since a call can fail after saving and can succeed without saving."""
    try:
        reason: Final = await _attempt(request, server_id)
        return None if await _has_usable_client(server_id) else reason
    except Exception as e:  # noqa: BLE001  # the server is installed; a failed read is reported, not a 500
        verbose_proxy_logger.warning("MCP client check failed for server_id=%s: %s", server_id, type(e).__name__)
        return _FAILED


async def _attempt(request: Request, server_id: str) -> str:
    """The reason to give if the server turns out to have no client after trying to register one."""
    try:
        if configured_proxy_base_url() is None:
            return _NO_PUBLIC_URL
        await asyncio.wait_for(_register_through_a_change(request, server_id), timeout=_DEADLINE_SECONDS)
    except asyncio.TimeoutError:
        return _TOO_SLOW
    except HTTPException as e:
        return str(e.detail)
    except Exception as e:  # noqa: BLE001  # any vendor failure is reported, not a 500
        verbose_proxy_logger.warning("MCP client registration failed for server_id=%s: %s", server_id, type(e).__name__)
        return _FAILED
    else:
        return _NO_CLIENT
    finally:
        # A vendor that was only briefly down must not keep the next sign-in waiting out the cooldown
        global_mcp_server_manager.end_oauth_discovery_cooldown(server_id)


async def _register_through_a_change(request: Request, server_id: str) -> None:
    """A save or reload mid-registration answers 503, so try once more with the server as it is now."""
    try:
        await _register(request, server_id)
    except HTTPException as e:
        if e.status_code != 503:
            raise
        await _register(request, server_id)


async def _register(request: Request, server_id: str) -> None:
    async with global_mcp_server_manager.catalog.operation():
        server: Final = global_mcp_server_manager.get_mcp_server_by_id(server_id)
        if server is None:
            return
        await register_client_with_server(
            request=request,
            mcp_server=server,
            client_name="LiteLLM Proxy",
            grant_types=("authorization_code", "refresh_token"),
            response_types=("code",),
            token_endpoint_auth_method="none",
            fallback_client_id=server_id,
        )


async def _has_usable_client(server_id: str) -> bool:
    prisma_client: Final = get_prisma_client_or_throw("Database not connected. Cannot read MCP OAuth client.")
    stored: Final = await get_mcp_server(prisma_client, server_id, use_writer=True)
    if stored is not None and stored.credentials and stored.credentials.get("client_id"):
        return True
    server: Final = global_mcp_server_manager.get_mcp_server_by_id(server_id)
    return server is not None and get_cimd_client_id(server) is not None
