"""
Regression tests for the gateway initialize instructions prefetch on
caller-credentialed MCP servers (BerriAI/litellm#60147).

Servers that can only authenticate with the caller's own credentials
(``auth_type: none`` + ``extra_headers`` passthrough, per-user env-var static
headers, or an auth type with no static token) were skipped entirely by
``ensure_upstream_initialize_instructions_cached``, so the gateway's first
``initialize`` returned no upstream ``instructions`` until a later ``tools/list``
or tool call filled the cache on the same replica. The fix probes such servers
with the caller's auth context the way ``tools/list`` does, bounded by the same
cooldown.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from litellm.proxy._types import MCPTransport
from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
from litellm.types.mcp import MCPAuth
from litellm.types.mcp_server.mcp_server_manager import MCPServer


@pytest.fixture(autouse=True)
def _clean_initialize_instruction_caches():
    yield
    global_mcp_server_manager._upstream_initialize_instructions_by_server_id.clear()
    global_mcp_server_manager._upstream_initialize_instructions_probed_at.clear()


def _per_user_server(server_id: str, **overrides) -> MCPServer:
    """A server that can only authenticate with the caller's own credentials."""
    defaults = dict(
        server_id=server_id,
        name=server_id,
        url="https://upstream.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        extra_headers=["Authorization"],
        instructions=None,
    )
    defaults.update(overrides)
    return MCPServer(**defaults)


def _auth_context(
    user_api_key_auth=None,
    raw_headers=None,
    mcp_auth_header=None,
    oauth2_headers=None,
    mcp_server_auth_headers=None,
    client_ip=None,
):
    """The 7-tuple shape of server.get_auth_context()."""
    return (
        user_api_key_auth,
        mcp_auth_header,
        None,  # mcp_servers
        mcp_server_auth_headers,
        oauth2_headers,
        raw_headers,
        client_ip,
    )


def _listing_side_effect(server: MCPServer, instructions_text: str | None):
    """Fill the instructions cache the way the real get_tools_page listing does."""
    fake_client = MagicMock()
    fake_client._last_initialize_instructions = instructions_text
    global_mcp_server_manager._remember_upstream_initialize_instructions(server, fake_client)
    return MagicMock()


class TestCallerCredentialedInitializeInstructions:
    @pytest.mark.asyncio
    async def test_first_initialize_without_tools_list_caches_instructions(self):
        """A per-user server is probed with the caller's credentials on the first
        initialize, so the instructions cache is filled without any tools/list."""
        server = _per_user_server("echo-1")
        listing = AsyncMock(side_effect=lambda server, **kwargs: _listing_side_effect(server, "FILTER ON THE SERVER"))
        caller_context = _auth_context(
            user_api_key_auth=MagicMock(),
            raw_headers={"authorization": "Bearer user-a"},
        )
        with (
            patch.object(global_mcp_server_manager, "get_tools_page", listing),
            patch.object(
                global_mcp_server_manager,
                "_caller_auth_context_for_probe",
                return_value=caller_context,
            ),
        ):
            await global_mcp_server_manager._ensure_upstream_initialize_instructions_cached(server)

        assert listing.await_count == 1
        kwargs = listing.await_args.kwargs
        assert kwargs["user_api_key_auth"] is caller_context[0]
        assert kwargs["raw_headers"] == {"authorization": "Bearer user-a"}
        assert kwargs["mcp_auth_header"] is None
        assert kwargs["use_tool_list_cache"] is False
        assert (
            global_mcp_server_manager._upstream_initialize_instructions_by_server_id["echo-1"] == "FILTER ON THE SERVER"
        )

    @pytest.mark.asyncio
    async def test_per_user_server_without_caller_credentials_does_not_probe(self):
        """No caller credentials in scope → no probe, exactly the previous behavior."""
        server = _per_user_server("echo-2")
        listing = AsyncMock()
        with (
            patch.object(global_mcp_server_manager, "get_tools_page", listing),
            patch.object(
                global_mcp_server_manager,
                "_caller_auth_context_for_probe",
                return_value=_auth_context(),
            ),
        ):
            await global_mcp_server_manager._ensure_upstream_initialize_instructions_cached(server)

        listing.assert_not_awaited()
        assert "echo-2" not in global_mcp_server_manager._upstream_initialize_instructions_by_server_id
        assert "echo-2" not in global_mcp_server_manager._upstream_initialize_instructions_probed_at

    @pytest.mark.asyncio
    async def test_caller_rejected_by_upstream_still_initializes(self):
        """An upstream auth rejection is absorbed: initialize completes without
        instructions, and the failed probe is recorded for the cooldown."""
        server = _per_user_server("echo-3")
        listing = AsyncMock(side_effect=HTTPException(status_code=401, detail="unauthorized"))
        with (
            patch.object(global_mcp_server_manager, "get_tools_page", listing),
            patch.object(
                global_mcp_server_manager,
                "_caller_auth_context_for_probe",
                return_value=_auth_context(user_api_key_auth=MagicMock(), raw_headers={"authorization": "Bearer x"}),
            ),
        ):
            await global_mcp_server_manager._ensure_upstream_initialize_instructions_cached(server)

        assert listing.await_count == 1
        assert "echo-3" not in global_mcp_server_manager._upstream_initialize_instructions_by_server_id
        assert "echo-3" in global_mcp_server_manager._upstream_initialize_instructions_probed_at

    @pytest.mark.asyncio
    async def test_cooldown_shared_after_caller_probe_with_no_upstream_instructions(self):
        """Upstream reachable but sends no instructions → next call within the
        cooldown window must not reconnect."""
        server = _per_user_server("echo-4")
        listing = AsyncMock(side_effect=lambda server, **kwargs: _listing_side_effect(server, None))
        with (
            patch.object(global_mcp_server_manager, "get_tools_page", listing),
            patch.object(
                global_mcp_server_manager,
                "_caller_auth_context_for_probe",
                return_value=_auth_context(user_api_key_auth=MagicMock(), raw_headers={"authorization": "Bearer x"}),
            ),
        ):
            await global_mcp_server_manager._ensure_upstream_initialize_instructions_cached(server)
            await global_mcp_server_manager._ensure_upstream_initialize_instructions_cached(server)

        assert listing.await_count == 1, "Second probe within cooldown must not reconnect to upstream"
        assert "echo-4" in global_mcp_server_manager._upstream_initialize_instructions_probed_at

    @pytest.mark.asyncio
    async def test_auth_type_without_static_token_routes_to_caller_probe(self):
        """Third caller-credential case: auth type set, no static token."""
        server = _per_user_server(
            "no-token-1",
            auth_type=MCPAuth.api_key,
            extra_headers=None,
            authentication_token=None,
        )
        listing = AsyncMock(side_effect=lambda server, **kwargs: _listing_side_effect(server, "caller instructions"))
        with (
            patch.object(global_mcp_server_manager, "get_tools_page", listing),
            patch.object(
                global_mcp_server_manager,
                "_caller_auth_context_for_probe",
                return_value=_auth_context(user_api_key_auth=MagicMock(), raw_headers={"authorization": "Bearer x"}),
            ),
        ):
            await global_mcp_server_manager._ensure_upstream_initialize_instructions_cached(server)

        assert listing.await_count == 1
        assert (
            global_mcp_server_manager._upstream_initialize_instructions_by_server_id["no-token-1"]
            == "caller instructions"
        )

    @pytest.mark.asyncio
    async def test_per_user_env_var_static_header_routes_to_caller_probe(self):
        """Second caller-credential case: static headers reference a per-user env var."""
        server = _per_user_server(
            "envvar-1",
            auth_type=None,
            extra_headers=None,
            static_headers={"Authorization": "Bearer ${MCP_USER_TOKEN}"},
            env_vars=[{"name": "MCP_USER_TOKEN", "scope": "user"}],
        )
        listing = AsyncMock(side_effect=lambda server, **kwargs: _listing_side_effect(server, "envvar instructions"))
        with (
            patch.object(global_mcp_server_manager, "get_tools_page", listing),
            patch.object(
                global_mcp_server_manager,
                "_caller_auth_context_for_probe",
                return_value=_auth_context(user_api_key_auth=MagicMock(), raw_headers={"authorization": "Bearer x"}),
            ),
        ):
            await global_mcp_server_manager._ensure_upstream_initialize_instructions_cached(server)

        assert listing.await_count == 1
        assert (
            global_mcp_server_manager._upstream_initialize_instructions_by_server_id["envvar-1"]
            == "envvar instructions"
        )


class TestUserlessProbeUnchanged:
    @pytest.mark.asyncio
    async def test_credential_capable_server_still_probes_userless(self):
        """A server with a static token still uses the userless probe and must not
        read the caller's auth context."""
        server = _per_user_server(
            "static-1",
            auth_type=MCPAuth.api_key,
            extra_headers=None,
            authentication_token="static-token",
        )
        fake_client = MagicMock()
        fake_client.run_with_session = AsyncMock(return_value="ok")
        fake_client._last_initialize_instructions = "upstream says hi"
        create = AsyncMock(return_value=fake_client)
        caller_ctx = MagicMock()

        with (
            patch.object(global_mcp_server_manager, "create_mcp_client", create),
            patch.object(global_mcp_server_manager, "get_tools_page", AsyncMock()),
            patch.object(global_mcp_server_manager, "_caller_auth_context_for_probe", caller_ctx),
        ):
            await global_mcp_server_manager._ensure_upstream_initialize_instructions_cached(server)

        create.assert_awaited_once()
        assert (
            global_mcp_server_manager._upstream_initialize_instructions_by_server_id["static-1"] == "upstream says hi"
        )
        caller_ctx.assert_not_called()
