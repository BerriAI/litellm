from litellm.proxy.mcp_server import operations as mcp_operations

"""Unit tests for MCP OAuth passthrough tool-fetch behavior."""

import asyncio
import logging
import sys
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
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
@pytest.mark.parametrize(
    ("request_path", "upstream_challenge", "expected_challenge"),
    [
        pytest.param(
            "/mcp/docs",
            'Bearer error="invalid_token", resource_metadata="https://upstream.example/.well-known/oauth-protected-resource"',
            'Bearer error="invalid_token", resource_metadata="https://upstream.example/.well-known/oauth-protected-resource"',
            id="preserves-upstream-challenge",
        ),
        pytest.param(
            "/mcp/docs",
            None,
            'Bearer resource_metadata="https://gateway.example/.well-known/oauth-protected-resource/mcp/docs"',
            id="fabricates-standard-gateway-challenge",
        ),
        pytest.param(
            "/docs/mcp",
            None,
            'Bearer resource_metadata="https://gateway.example/.well-known/oauth-protected-resource/docs/mcp"',
            id="fabricates-legacy-gateway-challenge",
        ),
    ],
)
async def test_client_reauth_denial_replaces_pending_tool_response_with_401(
    request_path: str,
    upstream_challenge: str | None,
    expected_challenge: str,
) -> None:
    send: Final = AsyncMock()
    gate: Final = OAuthScopeResponse(send, "https://gateway.example", request_path)
    started: Final = await _pending_listing_response(gate, send)

    gate.deny(
        MCPUpstreamAuthError(
            401,
            upstream_challenge,
            "docs",
            server_id="docs-id",
            client_reauth=True,
        )
    )
    await asyncio.wait_for(started, 1)

    start, body = [call.args[0] for call in send.await_args_list]
    assert start["status"] == 401
    assert dict(start["headers"])[b"www-authenticate"].decode() == expected_challenge
    assert body["body"] == b'{"detail":"Unauthorized"}'


@pytest.mark.asyncio
async def test_client_reauth_denial_ignores_plain_403_and_already_sent_headers() -> None:
    send_403: Final = AsyncMock()
    gate_403: Final = OAuthScopeResponse(send_403, "https://gateway.example", "/mcp/docs")
    started_403: Final = await _pending_listing_response(gate_403, send_403)
    gate_403.deny(MCPUpstreamAuthError(403, None, "docs", client_reauth=True))
    assert gate_403.pending
    gate_403.allow()
    await asyncio.wait_for(started_403, 1)
    assert send_403.await_args_list[0].args[0]["status"] == 200

    send_late: Final = AsyncMock()
    gate_late: Final = OAuthScopeResponse(send_late, "https://gateway.example", "/mcp/docs")
    started_late: Final = await _pending_listing_response(gate_late, send_late)
    gate_late.allow()
    await asyncio.wait_for(started_late, 1)
    gate_late.deny(MCPUpstreamAuthError(401, 'Bearer realm="api"', "docs", client_reauth=True))
    await gate_late({"type": "http.response.body", "body": b"late-error"})
    assert send_late.await_args_list[0].args[0]["status"] == 200
    assert send_late.await_args_list[1].args[0]["body"] == b"late-error"


async def _post_streamable_tool_call(
    *,
    server: MCPServer,
    upstream_handler,
    request_path: str,
    authorization: str | None,
    monkeypatch: pytest.MonkeyPatch,
    cold_worker: bool = False,
    mcp_servers: tuple[str, ...] | None = None,
    tool_name: str = "docs-ping",
):
    import httpx2
    from mcp.server.lowlevel import Server
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager

    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.mcp_server.mcp_context import active_mcp_request_ctx_var
    from litellm.proxy.mcp_server.scope_challenge import (
        SCOPE_RESPONSE_KEY,
        OAuthScopeResponse,
        finish_scope_response,
    )

    manager: Final = MCPServerManager(upstream_transport=httpx2.MockTransport(upstream_handler))
    manager.registry = {server.server_id: server}
    manager.config_mcp_servers = {server.server_id: server}
    if not cold_worker:
        manager._create_prefixed_tools([MCPTool(name="ping", inputSchema={"type": "object"})], server)
        manager.tool_name_to_mcp_server_name_mapping["ping"] = server.name
        manager.tool_name_to_mcp_server_name_mapping[tool_name] = server.name

    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", None)
    monkeypatch.setattr(proxy_server, "proxy_config", None)
    monkeypatch.setattr(mcp_operations, "global_mcp_server_manager", manager)

    async def on_call_tool(context, params):
        token: Final = active_mcp_request_ctx_var.set(context)
        try:
            caller: Final = None if server.is_true_passthrough else UserAPIKeyAuth(user_id="caller-1")
            auth_headers: Final = {"Authorization": authorization} if authorization else None
            raw_headers: Final = (
                {
                    "authorization": authorization,
                    **({"x-litellm-api-key": "gateway-caller-key"} if server.is_oauth_delegate else {}),
                }
                if authorization
                else None
            )
            op_context: Final = mcp_operations.prepare_context(
                user_api_key_auth=caller,
                mcp_servers=mcp_servers,
                oauth2_headers=auth_headers,
                raw_headers=raw_headers,
            )
            return await mcp_operations._execute_mcp_server_tool_call(op_context, params)
        finally:
            active_mcp_request_ctx_var.reset(token)

    lowlevel: Final = Server("streamable-reauth-test", on_call_tool=on_call_tool)
    lowlevel.middleware.append(finish_scope_response)
    session_manager: Final = StreamableHTTPSessionManager(lowlevel, stateless=True)

    async def app(scope, receive, send):
        gate: Final = OAuthScopeResponse(send, "https://gateway.example", request_path)
        scope[SCOPE_RESPONSE_KEY] = gate
        await session_manager.handle_request(scope, receive, gate)

    async with session_manager.run(), httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app)) as client:
        return await asyncio.wait_for(
            client.post(
                f"https://gateway.example{request_path}",
                headers={"Accept": "application/json, text/event-stream", "MCP-Protocol-Version": "2025-11-25"},
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": tool_name, "arguments": {}},
                },
            ),
            5,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("auth_type", [MCPAuth.true_passthrough, MCPAuth.oauth_delegate])
@pytest.mark.parametrize(
    ("request_path", "dcr_bridge", "upstream_www_auth", "expected_www_auth"),
    [
        pytest.param(
            "/mcp/docs",
            False,
            'Bearer error="invalid_token", resource_metadata="https://upstream.example/.well-known/oauth-protected-resource"',
            'Bearer error="invalid_token", resource_metadata="https://upstream.example/.well-known/oauth-protected-resource"',
            id="upstream-challenge-relayed",
        ),
        pytest.param(
            "/mcp/docs",
            False,
            None,
            'Bearer resource_metadata="https://gateway.example/.well-known/oauth-protected-resource/mcp/docs"',
            id="missing-challenge-fabricated-standard",
        ),
        pytest.param(
            "/docs/mcp",
            False,
            None,
            'Bearer resource_metadata="https://gateway.example/.well-known/oauth-protected-resource/docs/mcp"',
            id="missing-challenge-fabricated-legacy",
        ),
        pytest.param(
            "/mcp/docs",
            True,
            'Bearer resource_metadata="https://upstream.example/.well-known/oauth-protected-resource"',
            'Bearer resource_metadata="https://gateway.example/.well-known/oauth-protected-resource/mcp/docs"',
            id="dcr-bridge-suppresses-upstream-challenge",
        ),
    ],
)
async def test_streamable_http_client_forwarded_tools_call_returns_401_and_recovers_after_refresh(
    monkeypatch: pytest.MonkeyPatch,
    auth_type: MCPAuth,
    request_path: str,
    dcr_bridge: bool,
    upstream_www_auth: str | None,
    expected_www_auth: str,
) -> None:
    import json

    import httpx2

    scheme: Final = "Bearer"
    expired_header: Final = f"{scheme} expired-upstream-cred"
    refreshed_header: Final = f"{scheme} fresh-upstream-cred"

    def upstream(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            return httpx2.Response(200)
        payload: Final = json.loads(request.content)
        method: Final = payload.get("method")
        if method == "initialize":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {
                        "protocolVersion": "2025-11-25",
                        "serverInfo": {"name": "upstream", "version": "1"},
                        "capabilities": {"tools": {}},
                    },
                },
            )
        if method == "notifications/initialized":
            return httpx2.Response(202)
        if request.headers.get("authorization") != refreshed_header:
            headers: Final = {"www-authenticate": upstream_www_auth} if upstream_www_auth else {}
            return httpx2.Response(401, headers=headers, json={"error": "token_expired"})
        if method == "tools/list":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {"tools": [{"name": "ping", "inputSchema": {"type": "object"}}]},
                },
            )
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": payload["id"],
                "result": {"content": [{"type": "text", "text": "pong"}], "isError": False},
            },
        )

    server: Final = MCPServer(
        server_id="docs-id",
        name="docs_internal",
        alias="docs",
        url="https://upstream.example/mcp",
        transport=MCPTransport.http,
        auth_type=auth_type,
        dcr_bridge=dcr_bridge if dcr_bridge else None,
        allow_all_keys=True,
    )

    first: Final = await _post_streamable_tool_call(
        server=server,
        upstream_handler=upstream,
        request_path=request_path,
        authorization=expired_header,
        monkeypatch=monkeypatch,
        mcp_servers=("docs",),
    )
    assert first.status_code == 401
    assert first.headers["www-authenticate"] == expected_www_auth
    assert first.json() == {"detail": "Unauthorized"}

    retried: Final = await _post_streamable_tool_call(
        server=server,
        upstream_handler=upstream,
        request_path=request_path,
        authorization=refreshed_header,
        monkeypatch=monkeypatch,
        mcp_servers=("docs",),
    )
    assert retried.status_code == 200
    assert '"text":"pong"' in retried.text
    assert "www-authenticate" not in retried.headers


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("auth_type", "extra"),
    [
        pytest.param(MCPAuth.none, {}, id="none"),
        pytest.param(MCPAuth.api_key, {"authentication_token": "static-key"}, id="api-key"),
        pytest.param(MCPAuth.bearer_token, {"authentication_token": "static-token"}, id="bearer-token"),
        pytest.param(MCPAuth.basic, {"authentication_token": "user:pass"}, id="basic"),
        pytest.param(
            MCPAuth.oauth2,
            {
                "oauth2_flow": "client_credentials",
                "token_url": "https://idp.example/token",
                "client_id": "cid",
                "client_secret": "csec",
            },
            id="client-credentials",
        ),
    ],
)
async def test_streamable_http_static_auth_tools_call_401_stays_200_is_error(
    monkeypatch: pytest.MonkeyPatch,
    auth_type: MCPAuth,
    extra: dict[str, object],
) -> None:
    import json

    import httpx2

    def upstream(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            return httpx2.Response(200)
        payload: Final = json.loads(request.content)
        if payload.get("method") == "initialize":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {
                        "protocolVersion": "2025-11-25",
                        "serverInfo": {"name": "upstream", "version": "1"},
                        "capabilities": {"tools": {}},
                    },
                },
            )
        if payload.get("method") == "notifications/initialized":
            return httpx2.Response(202)
        return httpx2.Response(401, headers={"www-authenticate": 'Bearer realm="upstream"'})

    server: Final = MCPServer(
        server_id="docs-id",
        name="docs",
        alias="docs",
        url="https://upstream.example/mcp",
        transport=MCPTransport.http,
        auth_type=auth_type,
        allow_all_keys=True,
        **extra,
    )
    if auth_type == MCPAuth.oauth2:
        from litellm.proxy.mcp_server.outbound_credentials import Ok
        from litellm.proxy.mcp_server.outbound_credentials.httpx_auth import StaticHeaderAuth
        from litellm.proxy.mcp_server.outbound_credentials.types import AuthResolution, ResolvedCredential

        scheme: Final = "Bearer"
        monkeypatch.setattr(
            "litellm.proxy.mcp_server.upstream.resolve_credentials_with_source",
            AsyncMock(
                return_value=Ok(
                    ResolvedCredential(
                        auth=StaticHeaderAuth(f"{scheme} m2m-cred"),
                        source=AuthResolution.client_credentials,
                    )
                )
            ),
        )

    response: Final = await _post_streamable_tool_call(
        server=server,
        upstream_handler=upstream,
        request_path="/mcp/docs",
        authorization=None,
        monkeypatch=monkeypatch,
        mcp_servers=("docs",),
    )
    assert response.status_code == 200
    assert "www-authenticate" not in response.headers
    assert '"isError":true' in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize("auth_type", [MCPAuth.true_passthrough, MCPAuth.oauth_delegate])
async def test_streamable_http_client_forwarded_tools_call_plain_403_stays_200_is_error(
    monkeypatch: pytest.MonkeyPatch,
    auth_type: MCPAuth,
) -> None:
    import json

    import httpx2

    def upstream(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            return httpx2.Response(200)
        payload: Final = json.loads(request.content)
        if payload.get("method") == "initialize":
            return httpx2.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {
                        "protocolVersion": "2025-11-25",
                        "serverInfo": {"name": "upstream", "version": "1"},
                        "capabilities": {"tools": {}},
                    },
                },
            )
        if payload.get("method") == "notifications/initialized":
            return httpx2.Response(202)
        return httpx2.Response(403, json={"error": "forbidden"})

    server: Final = MCPServer(
        server_id="docs-id",
        name="docs",
        alias="docs",
        url="https://upstream.example/mcp",
        transport=MCPTransport.http,
        auth_type=auth_type,
        allow_all_keys=True,
    )
    scheme: Final = "Bearer"
    response: Final = await _post_streamable_tool_call(
        server=server,
        upstream_handler=upstream,
        request_path="/mcp/docs",
        authorization=f"{scheme} valid-but-forbidden",
        monkeypatch=monkeypatch,
        mcp_servers=("docs",),
    )
    assert response.status_code == 200
    assert "www-authenticate" not in response.headers
    assert '"isError":true' in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("auth_type", "expected_status"),
    [
        pytest.param(MCPAuth.true_passthrough, 401, id="true-passthrough"),
        pytest.param(MCPAuth.oauth_delegate, 401, id="oauth-delegate"),
        pytest.param(MCPAuth.none, 200, id="none-stays-is-error"),
    ],
)
async def test_streamable_http_cold_worker_tools_call_401_challenges_client_forwarded_modes(
    monkeypatch: pytest.MonkeyPatch,
    auth_type: MCPAuth,
    expected_status: int,
) -> None:
    import httpx2

    def upstream(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(401, headers={"www-authenticate": 'Bearer realm="upstream"'})

    server: Final = MCPServer(
        server_id="docs-id",
        name="docs",
        alias="docs",
        url="https://upstream.example/mcp",
        transport=MCPTransport.http,
        auth_type=auth_type,
        allow_all_keys=True,
    )
    scheme: Final = "Bearer"
    response: Final = await _post_streamable_tool_call(
        server=server,
        upstream_handler=upstream,
        request_path="/mcp/docs",
        authorization=f"{scheme} expired-upstream-cred",
        monkeypatch=monkeypatch,
        cold_worker=True,
        mcp_servers=("docs",),
    )
    assert response.status_code == expected_status
    if expected_status == 401:
        assert response.headers["www-authenticate"] == (
            'Bearer resource_metadata="https://gateway.example/.well-known/oauth-protected-resource/mcp/docs"'
        )
    else:
        assert "www-authenticate" not in response.headers
        assert '"isError":true' in response.text
