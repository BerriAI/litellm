from litellm.proxy.mcp_server import operations as mcp_operations

"""Unit tests for MCP OAuth passthrough tool-fetch behavior."""

import asyncio
import contextlib
import json
import logging
import sys
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import httpx
import httpx2
import pytest
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.types import ListToolsResult
from mcp.types import Tool as MCPTool

if sys.version_info < (3, 11):
    from exceptiongroup import ExceptionGroup


from litellm.proxy._types import MCPTransport
from litellm.proxy.mcp_server.exceptions import (
    TOKEN_EXCHANGE_SUBJECT_ERROR,
    MCPServerListError,
    MCPUpstreamAuthError,
)
from litellm.proxy.mcp_server.mcp_server_manager import (
    MCPServerManager,
    _extract_upstream_auth_failure,
)
from litellm.proxy.mcp_server.scope_challenge import OAuthScopeResponse, is_listing_request
from litellm.types.mcp import MCPAuth
from litellm.types.mcp_server.mcp_server_manager import MCPServer


def test_extract_upstream_auth_failure_finds_401_in_http_status_error():
    response = httpx.Response(
        status_code=401,
        headers={"www-authenticate": 'Bearer resource_metadata="https://x"'},
        request=httpx.Request("GET", "https://upstream/mcp"),
    )
    exc = httpx.HTTPStatusError("401", request=response.request, response=response)

    result = _extract_upstream_auth_failure(exc)
    assert result == (401, 'Bearer resource_metadata="https://x"')


def test_extract_upstream_auth_failure_walks_exception_group():
    response = httpx.Response(
        status_code=401,
        headers={"www-authenticate": "Bearer"},
        request=httpx.Request("GET", "https://upstream/mcp"),
    )
    inner = httpx.HTTPStatusError("401", request=response.request, response=response)

    try:
        raise ExceptionGroup("wrapped", [inner])
    except Exception as group:
        result = _extract_upstream_auth_failure(group)

    assert result == (401, "Bearer")


def test_extract_upstream_auth_failure_returns_none_for_non_auth():
    assert _extract_upstream_auth_failure(RuntimeError("boom")) is None


def _auth_status_error(status_code: int, www_authenticate: str) -> httpx.HTTPStatusError:
    response = httpx.Response(
        status_code=status_code,
        headers={"www-authenticate": www_authenticate},
        request=httpx.Request("GET", "https://upstream/mcp"),
    )
    return httpx.HTTPStatusError(str(status_code), request=response.request, response=response)


def test_extract_upstream_auth_failure_finds_401_behind_cause_chain():
    wrapper = RuntimeError("wrapped")
    wrapper.__cause__ = _auth_status_error(401, "Bearer")
    assert _extract_upstream_auth_failure(wrapper) == (401, "Bearer")


def test_extract_upstream_auth_failure_finds_401_behind_context_chain():
    wrapper = RuntimeError("wrapped")
    wrapper.__context__ = _auth_status_error(401, "Bearer")
    assert _extract_upstream_auth_failure(wrapper) == (401, "Bearer")


def test_extract_upstream_auth_failure_prefers_causal_chain_over_context():
    """A 403 raised incidentally while handling the real 401 (surviving only as ``__context__``)
    must not shadow the 401 on the explicit ``raise ... from`` chain."""
    wrapper = RuntimeError("wrapped")
    wrapper.__cause__ = _auth_status_error(401, "Bearer realm=real")
    wrapper.__context__ = _auth_status_error(403, "Bearer realm=incidental")
    assert _extract_upstream_auth_failure(wrapper) == (401, "Bearer realm=real")


@pytest.mark.asyncio
async def test_fetch_tools_from_passthrough_raises_on_upstream_401():
    manager = MCPServerManager()
    passthrough_server = MCPServer(
        server_id="p1",
        name="sample_docs",
        url="https://upstream/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        extra_headers=["Authorization"],
        oauth_passthrough=True,
    )

    response = httpx.Response(
        status_code=401,
        headers={"www-authenticate": 'Bearer resource_metadata="https://upstream"'},
        request=httpx.Request("GET", "https://upstream/mcp"),
    )
    upstream_error = httpx.HTTPStatusError("401", request=response.request, response=response)

    mock_client = MagicMock()
    mock_client.list_tools_result = AsyncMock(side_effect=upstream_error)

    with pytest.raises(MCPUpstreamAuthError) as exc_info:
        await manager._fetch_tools_with_timeout(mock_client, passthrough_server.name)

    assert exc_info.value.status_code == 401
    assert exc_info.value.www_authenticate == ('Bearer resource_metadata="https://upstream"')
    assert exc_info.value.server_name == "sample_docs"
    mock_client.list_tools_result.assert_awaited_with(raise_on_error=True)


@pytest.mark.asyncio
async def test_fetch_tools_from_delegated_oauth2_raises_on_upstream_401():
    manager = MCPServerManager()
    delegated_server = MCPServer(
        server_id="oauth1",
        name="delegated_docs",
        url="https://upstream/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth2,
        delegate_auth_to_upstream=True,
    )

    response = httpx.Response(
        status_code=401,
        headers={"www-authenticate": 'Bearer resource_metadata="https://upstream"'},
        request=httpx.Request("GET", "https://upstream/mcp"),
    )
    upstream_error = httpx.HTTPStatusError("401", request=response.request, response=response)

    mock_client = MagicMock()
    mock_client.list_tools_result = AsyncMock(side_effect=upstream_error)

    with pytest.raises(MCPUpstreamAuthError) as exc_info:
        await manager._fetch_tools_with_timeout(mock_client, delegated_server.name)

    assert exc_info.value.status_code == 401
    assert exc_info.value.www_authenticate == ('Bearer resource_metadata="https://upstream"')
    assert exc_info.value.server_name == "delegated_docs"
    mock_client.list_tools_result.assert_awaited_with(raise_on_error=True)


@pytest.mark.asyncio
async def test_fetch_tools_from_client_credentials_oauth2_surfaces_upstream_401():
    """The auth_type carve-out was removed: a client_credentials (M2M) server now
    surfaces an upstream 401 as MCPUpstreamAuthError too, instead of swallowing it
    to an empty list, so single-server routes can return a 401 challenge."""
    manager = MCPServerManager()
    m2m_server = MCPServer(
        server_id="oauth-m2m",
        name="m2m_docs",
        url="https://upstream/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth2,
        delegate_auth_to_upstream=True,
        oauth2_flow="client_credentials",
    )

    response = httpx.Response(
        status_code=401,
        headers={"www-authenticate": 'Bearer resource_metadata="https://upstream"'},
        request=httpx.Request("GET", "https://upstream/mcp"),
    )
    upstream_error = httpx.HTTPStatusError("401", request=response.request, response=response)

    mock_client = MagicMock()
    mock_client.list_tools_result = AsyncMock(side_effect=upstream_error)

    with pytest.raises(MCPUpstreamAuthError) as exc_info:
        await manager._fetch_tools_with_timeout(mock_client, m2m_server.name)

    assert exc_info.value.status_code == 401
    assert exc_info.value.server_name == "m2m_docs"
    mock_client.list_tools_result.assert_awaited_with(raise_on_error=True)


@pytest.mark.asyncio
async def test_fetch_tools_from_passthrough_returns_tools_on_success():
    manager = MCPServerManager()
    passthrough_server = MCPServer(
        server_id="p1",
        name="sample_docs",
        url="https://upstream/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        extra_headers=["Authorization"],
        oauth_passthrough=True,
    )

    tool: Final = MCPTool(name="list_documents", inputSchema={"type": "object"})
    mock_client = MagicMock()
    mock_client.list_tools_result = AsyncMock(return_value=ListToolsResult(tools=[tool]))

    listing: Final = await manager._fetch_tools_with_timeout(mock_client, passthrough_server.name)
    assert listing.tools == [tool]


@pytest.mark.parametrize("status_code", [401, 403])
@pytest.mark.parametrize(
    "public_detail", [None, TOKEN_EXCHANGE_SUBJECT_ERROR, "private failure", {"secret": "private"}]
)
def test_to_http_exception_preserves_upstream_www_authenticate(public_detail: object, status_code: int):
    err = MCPUpstreamAuthError(
        status_code=status_code,
        www_authenticate='Bearer resource_metadata="https://upstream/.well-known/oauth-protected-resource"',
        server_name="sample_docs",
        public_detail=public_detail,
    )

    http_exc = err.to_http_exception()
    assert http_exc.status_code == status_code
    assert http_exc.detail == (
        TOKEN_EXCHANGE_SUBJECT_ERROR
        if public_detail == TOKEN_EXCHANGE_SUBJECT_ERROR
        else "Forbidden"
        if status_code == 403
        else "Unauthorized"
    )
    assert http_exc.headers == {
        "www-authenticate": 'Bearer resource_metadata="https://upstream/.well-known/oauth-protected-resource"'
    }


def test_managed_reauth_replaces_an_upstream_challenge_with_the_gateway_challenge():
    err: Final = MCPUpstreamAuthError(
        status_code=401,
        www_authenticate='Bearer resource_metadata="https://upstream/.well-known/oauth-protected-resource"',
        server_name="sample_docs",
        managed_reauth=True,
    )

    http_exc: Final = err.to_http_exception(base_url="https://gateway.example.com/")
    assert http_exc.headers == {
        "www-authenticate": 'Bearer resource_metadata="https://gateway.example.com/.well-known/oauth-protected-resource/mcp/sample_docs"'
    }


def test_to_http_exception_skips_fabrication_when_base_url_missing():
    """Without ``base_url`` we cannot build an RFC 9728 §3.2-compliant absolute
    URI, so we omit the fabricated ``WWW-Authenticate`` challenge entirely
    instead of emitting a relative URI strict clients reject."""
    err = MCPUpstreamAuthError(
        status_code=401,
        www_authenticate=None,
        server_name="sample_docs",
    )

    http_exc = err.to_http_exception()
    assert http_exc.status_code == 401
    assert http_exc.headers is None


def test_to_http_exception_fabricates_absolute_resource_metadata_with_base_url():
    err = MCPUpstreamAuthError(
        status_code=401,
        www_authenticate=None,
        server_name="sample_docs",
    )

    http_exc = err.to_http_exception(base_url="https://gateway.example.com/")
    assert http_exc.status_code == 401
    assert http_exc.headers == {
        "www-authenticate": 'Bearer resource_metadata="https://gateway.example.com/.well-known/oauth-protected-resource/mcp/sample_docs"'
    }


def test_to_http_exception_skips_challenge_for_non_401_status():
    err = MCPUpstreamAuthError(
        status_code=403,
        www_authenticate=None,
        server_name="sample_docs",
    )

    http_exc = err.to_http_exception()
    assert http_exc.status_code == 403
    assert http_exc.headers is None


@pytest.mark.asyncio
async def test_fetch_tools_from_gateway_managed_surfaces_upstream_401():
    """An oauth2 server that is neither pass-through nor delegate now surfaces an
    upstream 401 as MCPUpstreamAuthError as well; the auth_type carve-out that
    swallowed it to [] was removed. A missing upstream WWW-Authenticate is carried
    through as None (the single-server route fabricates one from the gateway URL)."""
    manager = MCPServerManager()
    oauth2_server = MCPServer(
        server_id="o1",
        name="keycloak_whoami",
        url="https://upstream/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth2,
    )

    response = httpx.Response(
        status_code=401,
        headers={},
        request=httpx.Request("GET", "https://upstream/mcp"),
    )
    upstream_error = httpx.HTTPStatusError("401", request=response.request, response=response)
    mock_client = MagicMock()
    mock_client.list_tools_result = AsyncMock(side_effect=upstream_error)

    with pytest.raises(MCPUpstreamAuthError) as exc_info:
        await manager._fetch_tools_with_timeout(mock_client, oauth2_server.name)

    assert exc_info.value.status_code == 401
    assert exc_info.value.www_authenticate is None
    assert exc_info.value.server_name == "keycloak_whoami"
    mock_client.list_tools_result.assert_awaited_with(raise_on_error=True)


def _http_server(server_id: str, name: str, **kwargs) -> MCPServer:
    return MCPServer(
        server_id=server_id,
        name=name,
        alias=name,
        url=f"https://{name}/mcp",
        transport=MCPTransport.http,
        **kwargs,
    )


@pytest.mark.asyncio
async def test_aggregate_list_tools_absorbs_one_unauthenticated_server():
    """Regression: across the aggregate (/mcp), a delegate/passthrough server that raises
    MCPUpstreamAuthError must not empty every other server's tools. Re-raising it on the
    aggregate path (introduced with the passthrough feature) zeroed the whole list because the
    fan-out gather propagated it. The failed server now contributes an "auth_required" outcome
    instead of vanishing, so it stays distinguishable from a healthy server with no tools."""
    from unittest.mock import patch

    from mcp.types import Tool as MCPTool

    from litellm.proxy._types import UserAPIKeyAuth

    delegate = _http_server("s1", "delegate_docs", auth_type=MCPAuth.oauth2, delegate_auth_to_upstream=True)
    working = _http_server("s2", "working_docs", auth_type=MCPAuth.none)
    good_tool = MCPTool(name="working_docs-read", description="d", inputSchema={"type": "object"})

    async def fake_get_tools(server, **kwargs):
        if server.server_id == delegate.server_id:
            raise MCPUpstreamAuthError(status_code=401, www_authenticate=None, server_name=server.name)
        return [good_tool]

    with (
        patch.object(mcp_operations, "_get_allowed_mcp_servers", AsyncMock(return_value=[delegate, working])),
        patch.object(mcp_operations, "_prefetch_oauth_creds_for_user", AsyncMock(return_value={})),
        patch.object(mcp_operations, "_prepare_mcp_server_headers", MagicMock(return_value=(None, None))),
        patch.object(mcp_operations, "_get_user_oauth_extra_headers_from_db", AsyncMock(return_value=None)),
        patch.object(
            mcp_operations, "filter_tools_by_key_team_permissions", AsyncMock(side_effect=lambda tools, **k: tools)
        ),
        patch.object(
            mcp_operations.global_mcp_server_manager, "get_tools_from_server", AsyncMock(side_effect=fake_get_tools)
        ),
    ):
        listing = await mcp_operations._get_tools_from_mcp_servers(
            user_api_key_auth=UserAPIKeyAuth(token="h", user_id="u1"),
            mcp_auth_header=None,
            mcp_servers=None,
        )

    assert [t.name for t in listing.tools] == ["working_docs-read"]
    assert listing.outcomes["delegate_docs"].tag == "auth_required"
    assert listing.outcomes["working_docs"].tag == "ok"


@pytest.mark.asyncio
async def test_single_server_route_also_absorbs_upstream_auth_error() -> None:
    """A single-server route (/<server>/mcp) absorbs an upstream-auth error just like the aggregate:
    the failing server contributes no tools and an "auth_required" outcome rather than re-raising.
    The 401 a single-server request receives is sent through its scope response, not raised from here."""
    from unittest.mock import patch

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.mcp_context import mcp_gateway_server_name

    delegate = _http_server("s1", "delegate_docs", auth_type=MCPAuth.oauth2, delegate_auth_to_upstream=True)

    async def fake_get_tools(server, **kwargs):
        raise MCPUpstreamAuthError(status_code=401, www_authenticate=None, server_name=server.name)

    # /<server>/mcp sets the path-derived single-server scope; absorption must hold even then.
    token = mcp_gateway_server_name.set("delegate_docs")
    try:
        with (
            patch.object(mcp_operations, "_get_allowed_mcp_servers", AsyncMock(return_value=[delegate])),
            patch.object(mcp_operations, "_prefetch_oauth_creds_for_user", AsyncMock(return_value={})),
            patch.object(mcp_operations, "_prepare_mcp_server_headers", MagicMock(return_value=(None, None))),
            patch.object(mcp_operations, "_get_user_oauth_extra_headers_from_db", AsyncMock(return_value=None)),
            patch.object(
                mcp_operations.global_mcp_server_manager, "get_tools_from_server", AsyncMock(side_effect=fake_get_tools)
            ),
        ):
            listing = await mcp_operations._get_tools_from_mcp_servers(
                user_api_key_auth=UserAPIKeyAuth(token="h", user_id="u1"),
                mcp_auth_header=None,
                mcp_servers=["delegate_docs"],
            )
        assert listing.tools == []
        assert listing.outcomes["delegate_docs"].tag == "auth_required"
    finally:
        mcp_gateway_server_name.reset(token)


@pytest.mark.asyncio
async def test_aggregate_with_single_accessible_server_still_absorbs():
    """Regression for the route-misclassification: an aggregate request (/mcp, mcp_servers=None)
    from a key that can access exactly one server must still absorb that server's
    MCPUpstreamAuthError, not surface it. Keying the surface decision off the allowed count rather
    than the request filter would re-raise here and leave the aggregate broken for one-server
    permission sets."""
    from unittest.mock import patch

    from litellm.proxy._types import UserAPIKeyAuth

    delegate = _http_server("s1", "delegate_docs", auth_type=MCPAuth.oauth2, delegate_auth_to_upstream=True)

    async def fake_get_tools(server, **kwargs):
        raise MCPUpstreamAuthError(status_code=401, www_authenticate=None, server_name=server.name)

    with (
        patch.object(mcp_operations, "_get_allowed_mcp_servers", AsyncMock(return_value=[delegate])),
        patch.object(mcp_operations, "_prefetch_oauth_creds_for_user", AsyncMock(return_value={})),
        patch.object(mcp_operations, "_prepare_mcp_server_headers", MagicMock(return_value=(None, None))),
        patch.object(mcp_operations, "_get_user_oauth_extra_headers_from_db", AsyncMock(return_value=None)),
        patch.object(
            mcp_operations.global_mcp_server_manager, "get_tools_from_server", AsyncMock(side_effect=fake_get_tools)
        ),
    ):
        # Aggregate route: no explicit server filter, even though only one server is accessible.
        listing = await mcp_operations._get_tools_from_mcp_servers(
            user_api_key_auth=UserAPIKeyAuth(token="h", user_id="u1"),
            mcp_auth_header=None,
            mcp_servers=None,
        )

    assert listing.tools == []
    assert listing.outcomes["delegate_docs"].tag == "auth_required"


@pytest.mark.asyncio
async def test_fetch_tools_logs_upstream_request_details_on_500(caplog):
    manager = MCPServerManager()
    request = httpx.Request(
        "POST",
        "https://upstream/apis/mcp",
        headers={"Authorization": "Bearer upstream-token-0123456789"},
        content=b'{"method":"initialize","jsonrpc":"2.0","id":0}',
    )
    response = httpx.Response(500, request=request)
    mock_client = MagicMock()
    mock_client.list_tools_result = AsyncMock(
        side_effect=httpx.HTTPStatusError("500", request=request, response=response)
    )

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        with pytest.raises(MCPServerListError):
            await manager._fetch_tools_with_timeout(mock_client, "sample_docs")

    assert "POST https://upstream/ -> HTTP 500" in caplog.text
    assert '"method":"initialize"' in caplog.text
    assert "upstream-token-0123456789" not in caplog.text


@pytest.mark.asyncio
async def test_client_creation_failure_logs_sanitized_exchange(monkeypatch, caplog):
    manager = MCPServerManager()
    server = MCPServer(
        server_id="sample",
        name="sample",
        url="https://upstream/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
    )
    request = httpx.Request("POST", "https://upstream/mcp?credential=query-secret")
    response = httpx.Response(500, request=request, json={"error": "missing_scope"})
    error = httpx.HTTPStatusError("query-secret", request=request, response=response)
    monkeypatch.setattr(manager, "create_mcp_client", AsyncMock(side_effect=error))
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        with pytest.raises(MCPServerListError):
            await manager._get_tools_from_server(server)
    assert "POST https://upstream/ -> HTTP 500" in caplog.text
    assert "missing_scope" in caplog.text and "query-secret" not in caplog.text


@pytest.mark.parametrize(
    "oauth_headers,server_headers,authorized",
    [
        ({"Authorization": "Bearer upstream"}, None, True),
        ({"AUTHORIZATION": "Bearer upstream"}, None, True),
        ({"x-unrelated": "present"}, None, False),
        (None, {"catalog": {"Authorization": "Bearer scoped"}}, True),
        (None, {"other-server": {"Authorization": "Bearer unrelated"}}, False),
        (None, {"catalog": {"x-unrelated": "present"}}, False),
        (None, {"catalog": "Bearer legacy"}, True),
        (None, {"catalog": "   "}, False),
    ],
)
def test_passthrough_admission_recognizes_only_matching_authorization(oauth_headers, server_headers, authorized):
    from litellm.proxy.mcp_server.operations import _client_has_passthrough_authorization
    from litellm.types.mcp import MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    server = MCPServer(server_id="catalog", name="catalog", alias="catalog", transport=MCPTransport.http)
    assert _client_has_passthrough_authorization(server, oauth_headers, server_headers) is authorized


@pytest.mark.parametrize(
    "base_url, request_path, scope, expected",
    [
        (
            "https://gateway.test/proxy",
            "/alias/mcp",
            "tools.write",
            'Bearer resource_metadata="https://gateway.test/proxy/.well-known/oauth-protected-resource/alias/mcp", error="insufficient_scope", scope="tools.write"',
        ),
        (
            "https://gateway.test/proxy",
            "/mcp/alias",
            "",
            'Bearer resource_metadata="https://gateway.test/proxy/.well-known/oauth-protected-resource/mcp/alias", error="insufficient_scope"',
        ),
        (None, None, "tools.write", 'Bearer error="insufficient_scope", scope="tools.write"'),
    ],
)
def test_managed_step_up_challenge_uses_only_the_gateway_metadata(base_url, request_path, scope, expected):
    error = MCPUpstreamAuthError(status_code=403, www_authenticate=None, server_name="alias", required_scope=scope)
    response = error.to_http_exception(base_url=base_url, request_path=request_path)
    assert response.status_code == 403
    assert response.headers == {"www-authenticate": expected}


@pytest.mark.asyncio
async def test_scope_challenge_replaces_pending_stream_headers_once():
    from litellm.proxy.mcp_server.scope_challenge import OAuthScopeResponse

    send = AsyncMock()
    response = OAuthScopeResponse(send, "https://gateway.example", "/docs/mcp")
    headers: Final = asyncio.create_task(response({"type": "http.response.start", "status": 200, "headers": []}))
    body = asyncio.create_task(response({"type": "http.response.body", "body": b"event: message\n"}))
    await asyncio.sleep(0)
    send.assert_not_awaited()
    response.deny(MCPUpstreamAuthError(403, None, "docs", required_scope="tools.write"))
    await asyncio.wait_for(asyncio.gather(headers, body), 1)
    await response({"type": "http.response.body", "body": b"private tool error"})
    assert send.await_count == 2
    start, result = [call.args[0] for call in send.await_args_list]
    assert start["status"] == 403
    challenge = dict(start["headers"])[b"www-authenticate"].decode()
    assert challenge == (
        'Bearer resource_metadata="https://gateway.example/.well-known/oauth-protected-resource/docs/mcp", '
        'error="insufficient_scope", scope="tools.write"'
    )
    assert result["body"] == b'{"detail":"Forbidden"}'


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [ValueError, asyncio.CancelledError])
@pytest.mark.parametrize("fail_send", [False, True])
async def test_scope_middleware_releases_waiting_response_on_validation_or_cancellation(
    failure: type[BaseException],
    fail_send: bool,
) -> None:
    from mcp.server.context import ServerRequestContext
    from starlette.requests import Request

    from litellm.proxy.mcp_server.scope_challenge import SCOPE_RESPONSE_KEY, OAuthScopeResponse, finish_scope_response

    send: Final = AsyncMock(side_effect=BrokenPipeError("peer disconnected") if fail_send else None)
    gate: Final = OAuthScopeResponse(send, "https://gateway.example", "/mcp/docs")
    context: Final = ServerRequestContext(
        session=MagicMock(),
        lifespan_context={},
        protocol_version="2025-11-25",
        method="tools/call",
        request=Request({"type": "http", SCOPE_RESPONSE_KEY: gate}),
    )
    headers: Final = asyncio.create_task(gate({"type": "http.response.start", "status": 200, "headers": []}))
    await asyncio.sleep(0)
    with pytest.raises(failure):
        await finish_scope_response(context, AsyncMock(side_effect=failure))
    if fail_send:
        with pytest.raises(BrokenPipeError, match="peer disconnected"):
            await headers
    else:
        await headers
    await gate({"type": "http.response.body", "body": b"error"})
    assert not gate.pending
    assert send.await_args_list[-1].args[0]["type"] == ("http.response.start" if fail_send else "http.response.body")


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_send", [False, True])
async def test_scope_transport_owns_header_send_cancellation_and_errors(fail_send: bool) -> None:
    import httpx2
    from starlette.types import Message

    from litellm.proxy.mcp_server.legacy_callbacks import record_upstream_tool_authorization
    from litellm.proxy.mcp_server.scope_challenge import OAuthScopeResponse

    send_started: Final = asyncio.Event()
    send_stopped: Final = asyncio.Event()
    writable: Final = asyncio.Event()
    sent: Final[list[Message]] = []

    async def send(message: Message) -> None:
        sent.append(message)
        assert message["type"] == "http.response.start"
        send_started.set()
        try:
            if fail_send:
                raise BrokenPipeError("peer disconnected")
            await writable.wait()
        finally:
            send_stopped.set()

    gate: Final = OAuthScopeResponse(send, "https://gateway.example", "/mcp/docs")
    headers: Final = asyncio.create_task(gate({"type": "http.response.start", "status": 200, "headers": []}))
    body: Final = asyncio.create_task(gate({"type": "http.response.body", "body": b"result"}))
    await asyncio.sleep(0)
    assert not send_started.is_set()
    response: Final = httpx2.Response(
        200,
        request=httpx2.Request(
            "POST",
            "https://upstream.example/mcp",
            json={"method": "tools/call"},
        ),
    )
    try:
        await record_upstream_tool_authorization(response, pending=gate)
        await send_started.wait()
        if fail_send:
            with pytest.raises(BrokenPipeError, match="peer disconnected"):
                await headers
        else:
            headers.cancel()
            with pytest.raises(asyncio.CancelledError):
                await headers
        await body
        assert len(sent) == 1
        assert send_stopped.is_set()
    finally:
        writable.set()
        await send_stopped.wait()


@pytest.mark.asyncio
@pytest.mark.parametrize("allowed_before_start", [False, True])
async def test_scope_authorization_sends_stream_headers_before_the_first_body_chunk(allowed_before_start: bool) -> None:
    from starlette.types import Message

    from litellm.proxy.mcp_server.scope_challenge import OAuthScopeResponse

    send: Final = AsyncMock()
    gate: Final = OAuthScopeResponse(send, "https://gateway.example", "/mcp/docs")
    start: Final[Message] = {
        "type": "http.response.start",
        "status": 200,
        "headers": [(b"content-type", b"text/event-stream")],
    }
    if allowed_before_start:
        gate.allow()
    headers: Final = asyncio.create_task(gate(start))
    await asyncio.sleep(0)
    if not allowed_before_start:
        send.assert_not_awaited()
        gate.allow()
    await headers
    send.assert_awaited_once_with(start)
    await gate({"type": "http.response.body", "body": b"event: message\n", "more_body": True})
    assert send.await_args_list[-1].args[0]["body"] == b"event: message\n"
    assert send.await_count == 2


@pytest.mark.asyncio
async def test_scope_response_preserves_transport_validation_errors():
    from litellm.proxy.mcp_server.scope_challenge import OAuthScopeResponse

    send = AsyncMock()
    gate = OAuthScopeResponse(send, "https://gateway.example", "/mcp/docs")
    await gate({"type": "http.response.start", "status": 400, "headers": []})
    await gate({"type": "http.response.body", "body": b"invalid request"})
    assert send.await_args_list[0].args[0]["status"] == 400
    assert send.await_args_list[1].args[0]["body"] == b"invalid request"


@pytest.mark.asyncio
@pytest.mark.parametrize("denied", [False, True])
@pytest.mark.parametrize("stateless", [False, True])
@pytest.mark.parametrize("padding_size", [0, 131072])
async def test_streamable_sdk_relays_scope_challenge_before_committing_http_response(denied, stateless, padding_size):
    import httpx2
    from mcp.server.lowlevel import Server
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
    from mcp.types import CallToolResult, TextContent

    from litellm.proxy.mcp_server.legacy_callbacks import get_scope_response
    from litellm.proxy.mcp_server.mcp_context import active_mcp_request_ctx_var
    from litellm.proxy.mcp_server.scope_challenge import SCOPE_RESPONSE_KEY, OAuthScopeResponse, finish_scope_response

    async def call_tool(context, params):
        token = active_mcp_request_ctx_var.set(context)
        try:
            gate = get_scope_response()
            assert gate is not None
            if denied:
                gate.deny(MCPUpstreamAuthError(403, None, "docs", required_scope="tools.write"))
            return CallToolResult(content=[TextContent(type="text", text="done")])
        finally:
            active_mcp_request_ctx_var.reset(token)

    server = Server("scope-test", on_call_tool=call_tool)
    server.middleware.append(finish_scope_response)
    manager = StreamableHTTPSessionManager(server, stateless=stateless)

    async def app(scope, receive, send):
        response = OAuthScopeResponse(send, "https://gateway.example", "/mcp/docs")
        scope[SCOPE_RESPONSE_KEY] = response
        await manager.handle_request(scope, receive, response)

    async with manager.run():
        async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app)) as client:
            headers = {"Accept": "application/json, text/event-stream", "MCP-Protocol-Version": "2025-11-25"}
            if not stateless:
                initialized = await asyncio.wait_for(
                    client.post(
                        "https://gateway.example/mcp/docs",
                        headers=headers,
                        json={
                            "jsonrpc": "2.0",
                            "id": 0,
                            "method": "initialize",
                            "params": {
                                "protocolVersion": "2025-11-25",
                                "capabilities": {},
                                "clientInfo": {"name": "scope-test" + "x" * padding_size, "version": "1"},
                            },
                        },
                    ),
                    3,
                )
                assert initialized.status_code == 200
                headers["MCP-Session-Id"] = initialized.headers["mcp-session-id"]
                notified = await client.post(
                    "https://gateway.example/mcp/docs",
                    headers=headers,
                    json={"jsonrpc": "2.0", "method": "notifications/initialized"},
                )
                assert notified.status_code == 202
            response = await asyncio.wait_for(
                client.post(
                    "https://gateway.example/mcp/docs",
                    headers=headers,
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {"name": "write", "arguments": {"padding": "x" * padding_size}},
                    },
                ),
                3,
            )
    assert response.status_code == (403 if denied else 200)
    if denied:
        assert 'error="insufficient_scope"' in response.headers["www-authenticate"]
        assert response.json() == {"detail": "Forbidden"}
    else:
        assert '"text":"done"' in response.text
        assert "www-authenticate" not in response.headers


@pytest.mark.asyncio
async def test_scope_challenges_are_isolated_between_concurrent_requests():
    import httpx2
    from mcp.server.context import ServerRequestContext
    from starlette.requests import Request

    from litellm.proxy.mcp_server.legacy_callbacks import get_scope_response, record_upstream_tool_authorization
    from litellm.proxy.mcp_server.mcp_context import active_mcp_request_ctx_var
    from litellm.proxy.mcp_server.scope_challenge import SCOPE_RESPONSE_KEY, OAuthScopeResponse

    async def request_scope(denied):
        send = AsyncMock()
        gate = OAuthScopeResponse(send, "https://gateway.example", "/mcp/docs")
        context = ServerRequestContext(
            session=MagicMock(),
            lifespan_context={},
            protocol_version="2025-11-25",
            method="tools/call",
            request=Request({"type": "http", SCOPE_RESPONSE_KEY: gate}),
        )
        token = active_mcp_request_ctx_var.set(context)
        try:
            headers: Final = asyncio.create_task(gate({"type": "http.response.start", "status": 200, "headers": []}))
            await asyncio.sleep(0)
            assert get_scope_response() is gate
            if denied:
                gate.deny(MCPUpstreamAuthError(403, None, "docs", required_scope="tools.write"))
            else:
                await record_upstream_tool_authorization(
                    httpx2.Response(
                        200,
                        request=httpx2.Request("POST", "https://upstream.example/mcp", json={"method": "tools/call"}),
                    ),
                    pending=get_scope_response(),
                )
            await headers
            await gate({"type": "http.response.body", "body": b"done"})
            return send.await_args_list[0].args[0]["status"]
        finally:
            active_mcp_request_ctx_var.reset(token)

    assert await asyncio.gather(request_scope(True), request_scope(False)) == [403, 200]
    assert get_scope_response() is None


@pytest.mark.parametrize("body", [b"", b"{", b"[]", b'{"method":"initialize"}'])
def test_non_tool_payloads_do_not_hold_response_headers(body):
    from litellm.proxy.mcp_server.scope_challenge import is_tool_call_request, scope_response_from_request

    assert not is_tool_call_request(body)
    assert scope_response_from_request(None) is None


@pytest.mark.asyncio
async def test_scope_middleware_preserves_non_http_requests():
    from mcp.server.context import ServerRequestContext
    from mcp.types import CallToolResult, TextContent

    from litellm.proxy.mcp_server.scope_challenge import finish_scope_response

    context = ServerRequestContext(
        session=MagicMock(), lifespan_context={}, protocol_version="2025-11-25", method="tools/call"
    )

    async def call_next(request):
        return CallToolResult(content=[TextContent(type="text", text=request.method)])

    returned = await finish_scope_response(context, call_next)
    assert returned.content[0].text == "tools/call"


@pytest.mark.parametrize(
    ("server_name", "path", "resource"),
    [
        pytest.param("alpha", "/mcp/alpha,beta", "", id="several-servers-share-the-gateway-resource"),
        pytest.param("a,b", "/mcp/a,b", "/mcp/a,b", id="one-server-named-with-a-comma-keeps-its-own"),
    ],
)
def test_managed_reauth_metadata_follows_the_route_the_client_addressed(
    server_name: str, path: str, resource: str
) -> None:
    error: Final = MCPUpstreamAuthError(401, None, server_name, managed_reauth=True)

    response: Final = error.to_http_exception("https://gateway.test", path)

    assert response.headers["www-authenticate"] == (
        f'Bearer resource_metadata="https://gateway.test/.well-known/oauth-protected-resource{resource}"'
    )


@pytest.mark.parametrize("path", ["/mcp", "/toolset/demo/mcp"])
def test_managed_reauth_on_an_aggregate_route_names_the_aggregate_resource(path: str) -> None:
    from urllib.parse import urlsplit

    from mcp.shared.auth_utils import check_resource_allowed

    error: Final = MCPUpstreamAuthError(
        401,
        'Bearer resource_metadata="https://upstream/.well-known/oauth-protected-resource"',
        "docs",
        managed_reauth=True,
    )
    response: Final = error.to_http_exception("https://gateway.test", path)
    challenge: Final = response.headers["www-authenticate"]
    assert challenge == 'Bearer resource_metadata="https://gateway.test/.well-known/oauth-protected-resource"'
    metadata_path: Final = urlsplit(challenge.split('resource_metadata="', 1)[1].split('"', 1)[0]).path
    resource_path: Final = metadata_path.removeprefix("/.well-known/oauth-protected-resource")
    assert check_resource_allowed(
        requested_resource=f"https://gateway.test{path}",
        configured_resource=f"https://gateway.test{resource_path}",
    ), "the SDK must accept the advertised resource before it can reauthorize"


@pytest.mark.parametrize("path", ["/mcp", "/toolset/demo/mcp"])
def test_managed_step_up_metadata_matches_the_sdk_configured_resource(path):
    from urllib.parse import urlsplit

    from mcp.shared.auth_utils import check_resource_allowed

    error = MCPUpstreamAuthError(403, None, "docs", required_scope="tools.write")
    response = error.to_http_exception("https://gateway.test", path)
    challenge = response.headers["www-authenticate"]
    metadata = challenge.split('resource_metadata="', 1)[1].split('"', 1)[0]
    metadata_path = urlsplit(metadata).path
    resource_path = metadata_path.removeprefix("/.well-known/oauth-protected-resource")
    assert check_resource_allowed(
        requested_resource=f"https://gateway.test{path}",
        configured_resource=f"https://gateway.test{resource_path}",
    ), "the SDK must accept the advertised resource before it can reauthorize"


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (b'{"jsonrpc":"2.0","id":1,"method":"tools/list"}', True),
        (b'{"jsonrpc":"2.0","id":1,"method":"prompts/list"}', True),
        (b'{"jsonrpc":"2.0","id":1,"method":"resources/list"}', True),
        (b'{"jsonrpc":"2.0","id":1,"method":"resources/templates/list"}', True),
        (b'{"jsonrpc":"2.0","id":1,"method":"tools/call"}', False),
        (b'{"jsonrpc":"2.0","id":1,"method":"initialize"}', False),
        (b'{"jsonrpc":"2.0","id":1,"method":["tools/list"]}', False),
        (b'{"jsonrpc":"2.0","id":1}', False),
        (b"not json", False),
    ],
)
def test_listing_requests_are_recognised_by_method(body: bytes, expected: bool) -> None:
    assert is_listing_request(body) is expected


async def _pending_listing_response(gate: OAuthScopeResponse, send: AsyncMock) -> "asyncio.Task[None]":
    task: Final = asyncio.create_task(gate({"type": "http.response.start", "status": 200, "headers": []}))
    await asyncio.sleep(0)
    send.assert_not_awaited()
    return task


@pytest.mark.asyncio
async def test_reauth_denial_replaces_the_pending_listing_response_with_the_gateway_challenge() -> None:
    send: Final = AsyncMock()
    gate: Final = OAuthScopeResponse(send, "https://gateway.example", "/docs/mcp", reauthorize_as="docs")
    started: Final = await _pending_listing_response(gate, send)

    gate.deny_reauth()
    await asyncio.wait_for(started, 1)

    start, body = [call.args[0] for call in send.await_args_list]
    assert start["status"] == 401
    assert dict(start["headers"])[b"www-authenticate"].decode() == (
        'Bearer resource_metadata="https://gateway.example/.well-known/oauth-protected-resource/docs/mcp"'
    )
    assert body["body"] == b'{"detail":"Unauthorized"}'


@pytest.mark.asyncio
async def test_a_gate_that_does_not_reauthorize_ignores_a_reauth_denial() -> None:
    send: Final = AsyncMock()
    gate: Final = OAuthScopeResponse(send, "https://gateway.example", "/docs/mcp")
    started: Final = await _pending_listing_response(gate, send)

    gate.deny_reauth()
    assert gate.pending
    gate.allow()
    await asyncio.wait_for(started, 1)

    assert [call.args[0]["status"] for call in send.await_args_list] == [200]


@pytest.mark.asyncio
async def test_scope_step_up_denial_still_ignores_an_unauthorized_response() -> None:
    send: Final = AsyncMock()
    gate: Final = OAuthScopeResponse(send, "https://gateway.example", "/docs/mcp", reauthorize_as="docs")
    started: Final = await _pending_listing_response(gate, send)

    gate.deny(MCPUpstreamAuthError(401, None, "docs"))
    assert gate.pending
    gate.allow()
    await asyncio.wait_for(started, 1)

    assert [call.args[0]["status"] for call in send.await_args_list] == [200]


@pytest.mark.asyncio
async def test_managed_reauth_denial_replaces_the_pending_tool_response_with_the_gateway_challenge() -> None:
    send: Final = AsyncMock()
    gate: Final = OAuthScopeResponse(send, "https://gateway.example", "/docs/mcp")
    started: Final = await _pending_listing_response(gate, send)

    gate.deny(
        MCPUpstreamAuthError(
            401,
            'Bearer resource_metadata="https://upstream/.well-known/oauth-protected-resource"',
            "docs",
            managed_reauth=True,
        )
    )
    await asyncio.wait_for(started, 1)

    start, body = [call.args[0] for call in send.await_args_list]
    assert start["status"] == 401
    assert dict(start["headers"])[b"www-authenticate"].decode() == (
        'Bearer resource_metadata="https://gateway.example/.well-known/oauth-protected-resource/docs/mcp"'
    )
    assert body["body"] == b'{"detail":"Unauthorized"}'


@pytest.mark.asyncio
async def test_a_rejected_forwarded_token_challenges_the_tool_call_with_the_gateway_resource() -> None:
    send: Final = AsyncMock()
    gate: Final = OAuthScopeResponse(send, "https://gateway.example", "/docs/mcp", forwarded_token_server="docs")
    started: Final = await _pending_listing_response(gate, send)

    gate.deny(MCPUpstreamAuthError(401, 'Bearer error="invalid_token"', "docs_server_name", client_reauth=True))
    await asyncio.sleep(0)
    send.assert_not_awaited()
    gate.allow()
    await asyncio.wait_for(started, 1)

    start, _ = [call.args[0] for call in send.await_args_list]
    assert start["status"] == 401
    assert dict(start["headers"])[b"www-authenticate"].decode() == (
        'Bearer resource_metadata="https://gateway.example/.well-known/oauth-protected-resource/docs/mcp"'
    )


@pytest.mark.asyncio
async def test_a_gate_for_several_servers_ignores_a_rejected_forwarded_token() -> None:
    send: Final = AsyncMock()
    gate: Final = OAuthScopeResponse(send, "https://gateway.example", "/mcp")
    started: Final = await _pending_listing_response(gate, send)

    gate.deny(MCPUpstreamAuthError(401, None, "docs", client_reauth=True))
    assert gate.pending
    gate.allow()
    await asyncio.wait_for(started, 1)

    assert [call.args[0]["status"] for call in send.await_args_list] == [200]


@pytest.mark.asyncio
async def test_a_slow_tool_call_is_answered_200_once_the_hold_runs_out() -> None:
    send: Final = AsyncMock()
    gate: Final = OAuthScopeResponse(
        send, "https://gateway.example", "/docs/mcp", forwarded_token_server="docs", forwarded_token_hold_seconds=0.01
    )

    await asyncio.wait_for(gate({"type": "http.response.start", "status": 200, "headers": []}), 1)
    gate.deny(MCPUpstreamAuthError(401, None, "docs", client_reauth=True))

    assert [call.args[0]["status"] for call in send.await_args_list] == [200]


@pytest.mark.asyncio
async def test_a_gate_with_no_hold_limit_waits_for_the_verdict() -> None:
    send: Final = AsyncMock()
    gate: Final = OAuthScopeResponse(
        send, "https://gateway.example", "/docs/mcp", forwarded_token_server="docs", forwarded_token_hold_seconds=None
    )
    started: Final = await _pending_listing_response(gate, send)

    await asyncio.sleep(0.05)
    send.assert_not_awaited()
    gate.allow()
    await asyncio.wait_for(started, 1)

    assert send.await_args_list[0].args[0]["status"] == 200


@pytest.mark.asyncio
async def test_a_noted_rejection_is_still_challenged_when_the_hold_runs_out() -> None:
    send: Final = AsyncMock()
    gate: Final = OAuthScopeResponse(
        send, "https://gateway.example", "/docs/mcp", forwarded_token_server="docs", forwarded_token_hold_seconds=0.01
    )
    gate.deny(MCPUpstreamAuthError(401, None, "docs", client_reauth=True))

    await asyncio.wait_for(gate({"type": "http.response.start", "status": 200, "headers": []}), 1)

    assert send.await_args_list[0].args[0]["status"] == 401


_READS: Final = ("prompts/get", "resources/read")
_FORWARDING_MODES: Final = (MCPAuth.oauth_delegate, MCPAuth.true_passthrough)
_HTTP_TRANSPORTS: Final = (MCPTransport.http, MCPTransport.sse)
_LEGACY: Final = "2025-06-18"
_MODERN: Final = "2026-07-28"
_RESULTS: Final = {
    "initialize": {
        "protocolVersion": _LEGACY,
        "capabilities": {"prompts": {}, "resources": {}},
        "serverInfo": {"name": "reads", "version": "1"},
    },
    "tools/list": {"tools": []},
    "resources/list": {"resources": []},
    "resources/templates/list": {"resourceTemplates": []},
    "prompts/get": {"messages": [{"role": "user", "content": {"type": "text", "text": "prompt-ok"}}]},
    "resources/read": {"contents": [{"uri": "test://doc", "text": "resource-ok"}]},
}


@dataclass(frozen=True, slots=True)
class _ReadUpstream:
    url: str
    revoked: asyncio.Event
    finish_read: asyncio.Event
    read_statuses: list[int]
    read_errors: list[int]


def _read_upstream(monkeypatch: pytest.MonkeyPatch) -> _ReadUpstream:
    """An in-process upstream: 401 to everything once ``revoked``; ``read_statuses``/``read_errors`` fail only reads."""
    revoked: Final = asyncio.Event()
    finish_read: Final = asyncio.Event()
    finish_read.set()
    read_statuses: Final[list[int]] = []
    read_errors: Final[list[int]] = []

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if revoked.is_set():
            return httpx2.Response(401, headers={"WWW-Authenticate": 'Bearer error="invalid_token"'})
        if request.method != "POST":
            return httpx2.Response(405)
        body: Final = json.loads(request.content)
        if "id" not in body:
            return httpx2.Response(202)
        envelope: Final = {"jsonrpc": "2.0", "id": body["id"]}
        if body["method"] in _READS:
            await finish_read.wait()
            if read_statuses:
                return httpx2.Response(read_statuses[0])
            if read_errors:
                return httpx2.Response(200, json={**envelope, "error": {"code": read_errors[0], "message": "refused"}})
        return httpx2.Response(200, json={**envelope, "result": _RESULTS[body["method"]]})

    monkeypatch.setattr(mcp_operations.global_mcp_server_manager, "_upstream_transport", httpx2.MockTransport(respond))
    url: Final = f"https://{uuid.uuid4().hex}.example/mcp"
    return _ReadUpstream(url, revoked, finish_read, read_statuses, read_errors)


def _register(monkeypatch: pytest.MonkeyPatch, auth_type: MCPAuth, **settings: object) -> str:
    name: Final = "rd" + uuid.uuid4().hex[:8]
    server: Final = MCPServer(
        server_id=name,
        name=name,
        server_name=name,
        alias=name,
        auth_type=auth_type,
        allow_all_keys=True,
        **{"transport": MCPTransport.http, **settings},
    )
    monkeypatch.setitem(mcp_operations.global_mcp_server_manager.registry, name, server)
    return name


@contextlib.asynccontextmanager
async def _gateway(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[httpx2.AsyncClient]:
    """The real streamable HTTP handler, with session managers owned by this test's event loop."""
    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server import server as mcp_server
    from litellm.proxy.mcp_server.capabilities import MCP_LEGACY_VERSIONS

    monkeypatch.setitem(proxy_server.general_settings, "mcp_advertised_versions", [*MCP_LEGACY_VERSIONS, _MODERN])
    stateless: Final = StreamableHTTPSessionManager(mcp_server.server, stateless=True)
    stateful: Final = StreamableHTTPSessionManager(mcp_server.server, stateless=False)
    monkeypatch.setattr(mcp_server, "session_manager_stateless", stateless)
    monkeypatch.setattr(mcp_server, "session_manager_stateful", stateful)
    monkeypatch.setattr(mcp_server, "_SESSION_MANAGERS_INITIALIZED", True)
    async with stateless.run(), stateful.run():
        transport: Final = httpx2.ASGITransport(app=mcp_server.handle_streamable_http_mcp)
        async with httpx2.AsyncClient(transport=transport, base_url="http://gateway.example", timeout=20) as client:
            yield client


def _caller_headers(session: str | None = None) -> dict[str, str]:
    return {
        "Authorization": "Bearer " + uuid.uuid4().hex,
        "x-litellm-api-key": uuid.uuid4().hex,
        "Accept": "application/json, text/event-stream",
        **({"mcp-session-id": session} if session else {}),
    }


def _read_params(method: str, server: str) -> dict[str, object]:
    return {"name": f"{server}-greet"} if method == "prompts/get" else {"uri": "test://doc"}


async def _open_session(client: httpx2.AsyncClient, path: str, headers: dict[str, str]) -> str:
    opened: Final = await client.post(
        path,
        headers=headers,
        json={
            "jsonrpc": "2.0",
            "id": 0,
            "method": "initialize",
            "params": {"protocolVersion": _LEGACY, "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}},
        },
    )
    assert opened.status_code == 200, opened.text
    session: Final = opened.headers["mcp-session-id"]
    await client.post(
        path,
        headers={**headers, "mcp-session-id": session},
        json={"jsonrpc": "2.0", "method": "notifications/initialized"},
    )
    return session


async def _read(
    client: httpx2.AsyncClient,
    path: str,
    method: str,
    params: dict[str, object],
    protocol: str = _LEGACY,
    headers: dict[str, str] | None = None,
) -> httpx2.Response:
    modern: Final = {
        "MCP-Protocol-Version": _MODERN,
        "Mcp-Method": method,
        "Mcp-Name": str(params.get("name", params.get("uri"))),
    }
    meta: Final = {
        "io.modelcontextprotocol/protocolVersion": _MODERN,
        "io.modelcontextprotocol/clientInfo": {"name": "t", "version": "1"},
        "io.modelcontextprotocol/clientCapabilities": {},
    }
    return await client.post(
        path,
        headers={**(headers or _caller_headers()), **(modern if protocol == _MODERN else {})},
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": {**params, "_meta": meta} if protocol == _MODERN else params,
        },
    )


def _assert_read_challenge(response: httpx2.Response, server: str) -> None:
    assert response.status_code == 401, (response.status_code, response.text)
    assert response.headers["www-authenticate"] == (
        f'Bearer resource_metadata="http://gateway.example/.well-known/oauth-protected-resource/{server}/mcp"'
    )


def _assert_error_body(response: httpx2.Response, status: int = 200) -> None:
    assert response.status_code == status and '"error"' in response.text, (response.status_code, response.text)


@pytest.mark.asyncio
@pytest.mark.parametrize("in_session", [False, True], ids=["sessionless", "session"])
@pytest.mark.parametrize("transport", _HTTP_TRANSPORTS)
@pytest.mark.parametrize("auth_type", _FORWARDING_MODES)
@pytest.mark.parametrize("method", _READS)
async def test_a_rejected_credential_on_a_read_answers_401(
    monkeypatch: pytest.MonkeyPatch, method: str, auth_type: MCPAuth, transport: MCPTransport, in_session: bool
) -> None:
    upstream: Final = _read_upstream(monkeypatch)
    name: Final = _register(monkeypatch, auth_type, url=upstream.url, transport=transport)
    async with _gateway(monkeypatch) as client:
        path: Final = f"/{name}/mcp"
        headers: Final = _caller_headers()
        session: Final = await _open_session(client, path, headers) if in_session else None
        sent: Final = {**headers, **({"mcp-session-id": session} if session else {})}
        upstream.revoked.set()

        refused: Final = await _read(client, path, method, _read_params(method, name), headers=sent)

    _assert_read_challenge(refused, name)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", _READS)
async def test_a_rejected_credential_on_a_modern_read_answers_401(monkeypatch: pytest.MonkeyPatch, method: str) -> None:
    upstream: Final = _read_upstream(monkeypatch)
    name: Final = _register(monkeypatch, MCPAuth.oauth_delegate, url=upstream.url)
    async with _gateway(monkeypatch) as client:
        path: Final = f"/{name}/mcp"
        params: Final = _read_params(method, name)
        accepted: Final = await _read(client, path, method, params, _MODERN)
        upstream.revoked.set()
        refused: Final = await _read(client, path, method, params, _MODERN)

    assert accepted.status_code == 200 and "-ok" in accepted.text, accepted.text
    _assert_read_challenge(refused, name)


@pytest.mark.asyncio
@pytest.mark.parametrize("padding", [0, 8192], ids=["small", "large"])
@pytest.mark.parametrize("method", _READS)
async def test_an_accepted_read_returns_its_result(monkeypatch: pytest.MonkeyPatch, method: str, padding: int) -> None:
    upstream: Final = _read_upstream(monkeypatch)
    name: Final = _register(monkeypatch, MCPAuth.oauth_delegate, url=upstream.url)
    async with _gateway(monkeypatch) as client:
        params: Final = {**_read_params(method, name), "_meta": {"padding": "x" * padding}}
        response: Final = await _read(client, f"/{name}/mcp", method, params)

    assert response.status_code == 200 and "-ok" in response.text, response.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("protocol", "status", "code", "answered"),
    [
        (_LEGACY, 403, None, 200),
        (_LEGACY, 500, None, 200),
        (_LEGACY, None, -32602, 200),
        (_MODERN, 403, None, 200),
        (_MODERN, 500, None, 200),
        (_MODERN, None, -32602, 400),
        (_MODERN, None, -32601, 404),
    ],
)
@pytest.mark.parametrize("method", _READS)
async def test_other_read_failures_keep_their_answer(
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    protocol: str,
    status: int | None,
    code: int | None,
    answered: int,
) -> None:
    upstream: Final = _read_upstream(monkeypatch)
    upstream.read_statuses.extend(() if status is None else (status,))
    upstream.read_errors.extend(() if code is None else (code,))
    name: Final = _register(monkeypatch, MCPAuth.oauth_delegate, url=upstream.url)
    async with _gateway(monkeypatch) as client:
        response: Final = await _read(client, f"/{name}/mcp", method, _read_params(method, name), protocol)

    _assert_error_body(response, answered)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", _READS)
@pytest.mark.parametrize(
    ("auth_type", "settings"),
    [
        (MCPAuth.oauth_delegate, {"static_headers": {"Authorization": "Bearer " + uuid.uuid4().hex}}),
        (MCPAuth.bearer_token, {"authentication_token": uuid.uuid4().hex}),
        (MCPAuth.oauth_delegate, {"spec_path": "/openapi.json"}),
    ],
    ids=["static-authorization", "gateway-credential", "openapi"],
)
async def test_reads_without_a_client_credential_keep_their_answer(
    monkeypatch: pytest.MonkeyPatch, method: str, auth_type: MCPAuth, settings: dict[str, object]
) -> None:
    upstream: Final = _read_upstream(monkeypatch)
    upstream.revoked.set()
    name: Final = _register(monkeypatch, auth_type, url=upstream.url, **settings)
    async with _gateway(monkeypatch) as client:
        response: Final = await _read(client, f"/{name}/mcp", method, _read_params(method, name))

    _assert_error_body(response)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", _READS)
async def test_a_large_read_of_an_openapi_server_keeps_its_answer(monkeypatch: pytest.MonkeyPatch, method: str) -> None:
    """The routing peek cuts this body off before its method, so the server is held as for a tool call."""
    upstream: Final = _read_upstream(monkeypatch)
    upstream.revoked.set()
    name: Final = _register(monkeypatch, MCPAuth.oauth_delegate, url=upstream.url, spec_path="/openapi.json")
    async with _gateway(monkeypatch) as client:
        params: Final = {**_read_params(method, name), "_meta": {"padding": "x" * 8192}}
        body: Final = {"jsonrpc": "2.0", "id": 1, "params": params, "method": method}
        response: Final = await client.post(f"/{name}/mcp", headers=_caller_headers(), json=body)

    _assert_error_body(response)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", _READS)
async def test_an_accepted_upstream_status_releases_a_held_read(method: str) -> None:
    """Without waiting for the upstream to finish the result, well inside the 10 s limit."""
    from litellm.proxy.mcp_server.legacy_callbacks import record_upstream_tool_authorization

    send: Final = AsyncMock()
    gate: Final = OAuthScopeResponse(send, "https://gateway.example", "/docs/mcp", forwarded_token_server="docs")
    started: Final = await _pending_listing_response(gate, send)
    accepted: Final = httpx2.Response(
        200,
        headers={"content-type": "text/event-stream"},
        request=httpx2.Request("POST", "https://upstream.example/mcp", json={"method": method}),
    )

    await record_upstream_tool_authorization(accepted, pending=gate)
    await asyncio.wait_for(started, 1)

    assert send.await_args_list[0].args[0]["status"] == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("method", _READS)
async def test_a_read_naming_several_servers_keeps_its_answer(monkeypatch: pytest.MonkeyPatch, method: str) -> None:
    upstream: Final = _read_upstream(monkeypatch)
    upstream.revoked.set()
    name: Final = _register(monkeypatch, MCPAuth.oauth_delegate, url=upstream.url)
    bystander: Final = _register(monkeypatch, MCPAuth.oauth_delegate, url=upstream.url)
    async with _gateway(monkeypatch) as client:
        response: Final = await _read(client, f"/mcp/{name},{bystander}", method, _read_params(method, name))

    _assert_error_body(response)


async def _status_while_the_read_is_pending(
    path: str, method: str, params: dict[str, object], release: Callable[[], object]
) -> list[int]:
    """Drive the ASGI handler directly: the response must start while the upstream still holds the read."""
    from litellm.proxy.mcp_server.server import handle_streamable_http_mcp

    started: Final = asyncio.Event()
    statuses: Final[list[int]] = []
    body: Final = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode()
    chunks: Final = iter([{"type": "http.request", "body": body, "more_body": False}])

    async def receive() -> dict[str, object]:
        chunk: Final = next(chunks, None)
        if chunk is None:
            await asyncio.Event().wait()
        return chunk

    async def send(message: dict[str, object]) -> None:
        if message["type"] == "http.response.start":
            statuses.append(message["status"])
            started.set()

    headers: Final = {**_caller_headers(), "Content-Type": "application/json"}
    scope: Final = {
        "type": "http",
        "method": "POST",
        "path": path,
        "query_string": b"",
        "headers": [(key.lower().encode(), value.encode()) for key, value in headers.items()],
        "client": ("127.0.0.1", 1),
        "server": ("gateway.example", 80),
        "scheme": "http",
    }
    handling: Final = asyncio.create_task(handle_streamable_http_mcp(scope, receive, send))
    try:
        await asyncio.wait_for(started.wait(), 5)
    finally:
        release()
    await asyncio.wait_for(handling, 10)
    return statuses


@pytest.mark.asyncio
@pytest.mark.parametrize("method", _READS)
async def test_a_slow_read_starts_its_response(monkeypatch: pytest.MonkeyPatch, method: str) -> None:
    monkeypatch.setattr("litellm.proxy.mcp_server.server.FORWARDED_TOKEN_HOLD_SECONDS", 0)
    upstream: Final = _read_upstream(monkeypatch)
    upstream.finish_read.clear()
    name: Final = _register(monkeypatch, MCPAuth.oauth_delegate, url=upstream.url)
    async with _gateway(monkeypatch):
        statuses: Final = await _status_while_the_read_is_pending(
            f"/{name}/mcp", method, _read_params(method, name), upstream.finish_read.set
        )

    assert statuses == [200]


@pytest.mark.asyncio
@pytest.mark.parametrize("method_last", [False, True], ids=["method-first", "method-last"])
@pytest.mark.parametrize("method", _READS)
async def test_a_large_read_is_still_challenged(
    monkeypatch: pytest.MonkeyPatch, method: str, method_last: bool
) -> None:
    upstream: Final = _read_upstream(monkeypatch)
    upstream.revoked.set()
    name: Final = _register(monkeypatch, MCPAuth.oauth_delegate, url=upstream.url)
    async with _gateway(monkeypatch) as client:
        params: Final = {**_read_params(method, name), "_meta": {"padding": "x" * 8192}}
        fields: Final = (("jsonrpc", "2.0"), ("id", 1), ("method", method), ("params", params))
        body: Final = dict((*fields[:2], fields[3], fields[2]) if method_last else fields)

        response: Final = await client.post(f"/{name}/mcp", headers=_caller_headers(), json=body)

    _assert_read_challenge(response, name)
