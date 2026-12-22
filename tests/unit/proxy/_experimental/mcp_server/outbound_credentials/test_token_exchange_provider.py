"""Tests for the token_exchange composition root: the built exchanger and the HTTP edge contract.

`build_token_exchanger` wires the pure exchanger to its runtime edges; `_post_exchange_endpoint` is
the I/O edge that maps any transport/HTTP failure to None and parses a JSON body on success.
"""

import socket
from unittest.mock import patch

import pytest

from litellm.proxy._experimental.mcp_server.outbound_credentials.token_exchange_provider import (
    _post_exchange_endpoint,
    build_token_exchanger,
)
from litellm.proxy._experimental.mcp_server.outbound_credentials.token_exchanger import (
    OboTokenExchanger,
    SubjectTokenRejected,
    TokenExchangeClientError,
    TokenExchangeEndpointRefused,
)

_HTTP_CLIENT = "litellm.llms.custom_httpx.http_handler.get_async_httpx_client"


def _client_raising_4xx(body: object):
    """An httpx client whose POST returns a 4xx whose ``raise_for_status`` raises an HTTPStatusError
    carrying ``body`` as its JSON, so the RFC 6749 error-code classification can be driven."""
    import httpx

    request = httpx.Request("POST", "https://idp/token")
    response = httpx.Response(400, json=body, request=request)

    class _Resp:
        def raise_for_status(self) -> None:
            raise httpx.HTTPStatusError("bad request", request=request, response=response)

    class _Client:
        async def post(self, url, headers, data, follow_redirects=None):
            return _Resp()

    return _Client()


def test_build_token_exchanger_returns_an_exchanger():
    assert isinstance(build_token_exchanger(), OboTokenExchanger)


def test_build_gives_each_caller_an_independent_cache():
    # Separate builds must not share a cache, so one egress instance cannot serve another's tokens.
    assert build_token_exchanger() is not build_token_exchanger()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("dns_error", "reason"),
    [
        (socket.gaierror(socket.EAI_AGAIN, "test DNS timeout"), "DNS resolution failed"),
        (None, "No addresses found"),
    ],
)
async def test_post_logs_lookup_failure_and_returns_none(
    dns_error: socket.gaierror | None, reason: str, caplog: pytest.LogCaptureFixture
) -> None:
    with patch("socket.getaddrinfo", side_effect=dns_error, return_value=[]):
        result = await _post_exchange_endpoint("https://token.test/token", {}, {})

    assert result is None
    assert reason in caplog.text


@pytest.mark.asyncio
async def test_post_returns_none_on_transport_error():
    with patch(_HTTP_CLIENT, side_effect=RuntimeError("boom")):
        result = await _post_exchange_endpoint("https://idp/token", {"grant_type": "x"}, {})
    assert result is None


@pytest.mark.asyncio
async def test_post_parses_json_body_on_success():
    class _Resp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {"access_token": "x", "expires_in": 60}

    class _Client:
        async def post(self, url, headers, data, follow_redirects=None):
            return _Resp()

    with patch(_HTTP_CLIENT, return_value=_Client()):
        result = await _post_exchange_endpoint("https://idp/token", {"grant_type": "x"}, {})
    assert result == {"access_token": "x", "expires_in": 60}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code", ["invalid_client", "unauthorized_client", "unsupported_grant_type", "invalid_target", "invalid_scope"]
)
async def test_post_maps_gateway_fault_4xx_to_client_error(code):
    # RFC 6749 5.2 gateway-fault codes must raise TokenExchangeClientError (-> 500), not the caller 401.
    with patch(_HTTP_CLIENT, return_value=_client_raising_4xx({"error": code})):
        with pytest.raises(TokenExchangeClientError):
            await _post_exchange_endpoint("https://idp/token", {"grant_type": "x"}, {})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [{"error": "invalid_grant"}, {"error": "invalid_request"}, {}, {"error": 123}, "not-json-object"],
    ids=["invalid_grant", "invalid_request", "no_error", "non_str_error", "non_dict"],
)
async def test_post_maps_subject_fault_4xx_to_subject_rejected(body):
    # A subject-fault code (or an unparseable/absent error) is the caller's problem -> SubjectTokenRejected (401).
    with patch(_HTTP_CLIENT, return_value=_client_raising_4xx(body)):
        with pytest.raises(SubjectTokenRejected):
            await _post_exchange_endpoint("https://idp/token", {"grant_type": "x"}, {})


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [["a", "b"], "a-string", 42], ids=["list", "str", "int"])
async def test_post_returns_none_on_non_object_json(payload):
    # A valid-but-non-object JSON body must become a miss, not crash field parsing downstream.
    class _Resp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> object:
            return payload

    class _Client:
        async def post(self, url, headers, data, follow_redirects=None):
            return _Resp()

    with patch(_HTTP_CLIENT, return_value=_Client()):
        result = await _post_exchange_endpoint("https://idp/token", {"grant_type": "x"}, {})
    assert result is None


@pytest.mark.asyncio
async def test_post_threads_step_up_error_and_claims_into_subject_rejected():
    # Entra Conditional Access: the 4xx body's machine code and claims blob must ride on the
    # rejection so the edge challenge can drive the client's step-up; error_description never does.
    claims = '{"access_token":{"acrs":{"essential":true,"value":"c1"}}}'
    body = {
        "error": "interaction_required",
        "error_description": "AADSTS50079: the user must enroll MFA",
        "claims": claims,
    }
    with patch(_HTTP_CLIENT, return_value=_client_raising_4xx(body)):
        with pytest.raises(SubjectTokenRejected) as exc_info:
            await _post_exchange_endpoint("https://idp/token", {"grant_type": "x"}, {})
    assert exc_info.value.claims == claims
    assert "AADSTS50079" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_post_subject_rejection_without_claims_carries_none_claims():
    with patch(_HTTP_CLIENT, return_value=_client_raising_4xx({"error": "invalid_grant"})):
        with pytest.raises(SubjectTokenRejected) as exc_info:
            await _post_exchange_endpoint("https://idp/token", {"grant_type": "x"}, {})
    assert exc_info.value.claims is None


@pytest.mark.asyncio
async def test_post_gateway_fault_still_wins_when_claims_are_present():
    # A gateway-fault code stays a 500-class TokenExchangeClientError even if the body carries
    # claims; the caller cannot fix invalid_client by stepping up.
    body = {"error": "invalid_client", "claims": '{"access_token":{}}'}
    with patch(_HTTP_CLIENT, return_value=_client_raising_4xx(body)):
        with pytest.raises(TokenExchangeClientError):
            await _post_exchange_endpoint("https://idp/token", {"grant_type": "x"}, {})


@pytest.mark.asyncio
async def test_post_exchange_endpoint_rejects_unconfigured_local_urls_and_disables_redirects():
    from unittest.mock import AsyncMock, MagicMock

    mock_client = AsyncMock()
    with patch(_HTTP_CLIENT, return_value=mock_client):
        with pytest.raises(TokenExchangeEndpointRefused):
            await _post_exchange_endpoint("http://127.0.0.1:9/token", {"grant_type": "x"}, {})
    mock_client.post.assert_not_called()

    ok_resp = MagicMock()
    ok_resp.raise_for_status = MagicMock()
    ok_resp.json.return_value = {"access_token": "obo-tok", "expires_in": 60}
    mock_client.post.return_value = ok_resp
    with patch(_HTTP_CLIENT, return_value=mock_client):
        allowed = await _post_exchange_endpoint("https://idp.example.com/token", {"grant_type": "x"}, {})
    assert allowed == {"access_token": "obo-tok", "expires_in": 60}
    assert mock_client.post.call_args.kwargs["follow_redirects"] is False


@pytest.mark.asyncio
async def test_build_token_exchanger_honors_origin_and_config_trust():
    from unittest.mock import AsyncMock, MagicMock

    from litellm.proxy._experimental.mcp_server.outbound_credentials.adapter import to_server_spec
    from litellm.proxy._experimental.mcp_server.outbound_credentials.result import Error, Ok
    from litellm.proxy._experimental.mcp_server.outbound_credentials.token_exchange_provider import (
        build_token_exchanger,
    )
    from litellm.proxy._experimental.mcp_server.outbound_credentials.types import TokenExchangeConfig
    from litellm.types.mcp import MCPAuth, MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    mock_client = AsyncMock()
    ok_resp = MagicMock()
    ok_resp.raise_for_status = MagicMock()
    ok_resp.json.return_value = {"access_token": "priv-obo", "expires_in": 60}
    mock_client.post.return_value = ok_resp

    async def _run(
        *,
        endpoint: str,
        oauth_endpoints_from_config: bool = False,
        configured_endpoint: str | None = None,
    ):
        server = MCPServer(
            server_id="srv-obo",
            name="srv-obo",
            url="http://127.0.0.1:9100/mcp",
            transport=MCPTransport.http,
            auth_type=MCPAuth.oauth2_token_exchange,
            client_id="cid",
            client_secret="csec",
            token_exchange_endpoint=configured_endpoint,
            token_url=endpoint,
            configured_token_url=endpoint if oauth_endpoints_from_config and not configured_endpoint else None,
            oauth_endpoints_from_config=oauth_endpoints_from_config,
        )
        spec = to_server_spec(server)
        assert spec is not None and isinstance(spec.config, TokenExchangeConfig)
        with patch(_HTTP_CLIENT, return_value=mock_client):
            return await build_token_exchanger().exchange("test-subject-token", spec, spec.config)

    # 1. Same-origin private endpoint without explicit config is blocked
    res = await _run(
        endpoint="http://127.0.0.1:9100/oauth/token",
    )
    assert isinstance(res, Error)
    mock_client.post.assert_not_called()

    # 2. Exact YAML-configured private exchange endpoint on another host allowed
    mock_client.post.reset_mock()
    res = await _run(
        endpoint="http://127.0.0.1:9200/oauth/token",
        configured_endpoint="http://127.0.0.1:9200/oauth/token",
        oauth_endpoints_from_config=True,
    )
    assert isinstance(res, Ok) and res.ok.access_token == "priv-obo"
    assert mock_client.post.call_args.kwargs["follow_redirects"] is False

    # 3. Unapproved different-port private endpoint blocked
    mock_client.post.reset_mock()
    res = await _run(
        endpoint="http://127.0.0.1:9999/oauth/token",
    )
    assert isinstance(res, Error)
    mock_client.post.assert_not_called()

    # 4. Unadmitted server blocked
    mock_client.post.reset_mock()
    res = await _run(endpoint="http://127.0.0.1:9100/oauth/token")
    assert isinstance(res, Error)
    mock_client.post.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured", "field"),
    [
        ({"token_exchange_endpoint": "http://127.0.0.1:9/token"}, "token_exchange_endpoint"),
        ({"token_url": "http://127.0.0.1:9/token"}, "token_url"),
    ],
)
async def test_refused_exchange_endpoint_names_the_field_that_holds_it(configured: dict[str, str], field: str) -> None:
    from litellm.proxy._experimental.mcp_server.outbound_credentials.adapter import to_server_spec
    from litellm.proxy._experimental.mcp_server.outbound_credentials.result import Error
    from litellm.proxy._experimental.mcp_server.outbound_credentials.types import CredError, TokenExchangeConfig
    from litellm.types.mcp import MCPAuth, MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    server = MCPServer(
        server_id="srv-obo",
        name="srv-obo",
        url="https://upstream.test/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth2_token_exchange,
        client_id="cid",
        client_secret="csec",
        **configured,
    )
    spec = to_server_spec(server)
    assert spec is not None and isinstance(spec.config, TokenExchangeConfig)

    res = await build_token_exchanger().exchange("test-subject-token", spec, spec.config)

    assert res == Error(CredError.of_oauth_endpoint_refused(field))
