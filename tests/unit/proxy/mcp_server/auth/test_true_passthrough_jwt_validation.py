"""Unit tests for stateless JWT validation core on ``true_passthrough`` MCP servers."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler
from litellm.types.mcp import MCPAuth, MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer


def _bearer(token: str) -> str:
    return " ".join(("Bearer", token))


def _make_true_passthrough_server(
    *,
    server_id: str = "tp-1",
    name: str = "att_tp",
    accepted_audiences: list[str] | None = None,
    required_scopes: list[str] | None = None,
    scopes_jwt_field: str = "scp",
) -> MCPServer:
    return MCPServer(
        server_id=server_id,
        name=name,
        alias=name,
        url="https://upstream.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.true_passthrough,
        accepted_audiences=accepted_audiences,
        required_scopes=required_scopes,
        scopes_jwt_field=scopes_jwt_field,
    )


def _make_request(path: str = "/att_tp/mcp") -> Request:
    return Request(
        {
            "type": "http",
            "scheme": "https",
            "server": ("gateway.example.com", 443),
            "path": path,
            "root_path": "",
            "headers": [(b"host", b"gateway.example.com")],
        }
    )


@pytest.mark.asyncio
async def test_unconfigured_true_passthrough_skips_jwt_verification() -> None:
    server: Final = _make_true_passthrough_server()
    with patch("litellm.proxy.auth.jwt.verify", new_callable=AsyncMock) as mock_verify:
        denial: Final = await MCPRequestHandler.check_single_true_passthrough_server(
            server,
            raw_credential=None,
        )
    assert denial is None
    mock_verify.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_credential", [None, "", _bearer("opaque-non-jwt-token")])
async def test_configured_true_passthrough_rejects_missing_or_opaque_token(
    raw_credential: str | None,
) -> None:
    server: Final = _make_true_passthrough_server(accepted_audiences=["api://att-billing-mcp"])
    denial: Final = await MCPRequestHandler.check_single_true_passthrough_server(
        server,
        raw_credential=raw_credential,
    )
    assert denial is not None
    assert denial.status_code == 401


@pytest.mark.asyncio
async def test_configured_true_passthrough_rejects_failed_assertion_verification() -> None:
    server: Final = _make_true_passthrough_server(accepted_audiences=["api://att-billing-mcp"])
    fake_settings: Final = SimpleNamespace()

    with (
        patch("litellm.proxy.auth.core.proxy_settings", return_value=fake_settings),
        patch(
            "litellm.proxy.auth.jwt.verify",
            new_callable=AsyncMock,
            side_effect=Exception("Validation fails: Audience doesn't match"),
        ) as mock_verify,
    ):
        denial: Final = await MCPRequestHandler.check_single_true_passthrough_server(
            server,
            raw_credential=_bearer("fake.jwt.token"),
        )
    assert denial is not None
    assert denial.status_code == 401
    assert denial.challenge_error == "invalid_token"
    mock_verify.assert_awaited_once_with(
        fake_settings,
        "fake.jwt.token",
        audience=["api://att-billing-mcp"],
    )


@pytest.mark.asyncio
async def test_configured_true_passthrough_enforces_required_scopes_and_nested_claim() -> None:
    server: Final = _make_true_passthrough_server(
        accepted_audiences=["api://att-billing-mcp"],
        required_scopes=["Mcp.Invoke"],
        scopes_jwt_field="resource_access.mcp.roles",
    )
    fake_settings: Final = SimpleNamespace()

    with (
        patch("litellm.proxy.auth.core.proxy_settings", return_value=fake_settings),
        patch(
            "litellm.proxy.auth.jwt.verify",
            new_callable=AsyncMock,
            return_value={"aud": "api://att-billing-mcp", "resource_access": {"mcp": {"roles": ["Other.Role"]}}},
        ),
    ):
        missing_denial: Final = await MCPRequestHandler.check_single_true_passthrough_server(
            server,
            raw_credential=_bearer("fake.jwt.token"),
        )
    assert missing_denial is not None
    assert missing_denial.status_code == 403
    assert missing_denial.challenge_error == "insufficient_scope"
    assert missing_denial.challenge_scope == "Mcp.Invoke"

    with (
        patch("litellm.proxy.auth.core.proxy_settings", return_value=fake_settings),
        patch(
            "litellm.proxy.auth.jwt.verify",
            new_callable=AsyncMock,
            return_value={
                "aud": "api://att-billing-mcp",
                "resource_access": {"mcp": {"roles": ["Mcp.Invoke", "Other.Role"]}},
            },
        ),
    ):
        ok_denial: Final = await MCPRequestHandler.check_single_true_passthrough_server(
            server,
            raw_credential=_bearer("fake.jwt.token"),
        )
    assert ok_denial is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("claims", "expected_status", "expected_header_tokens"),
    [
        (
            {"aud": "api://other-server", "scp": "mcp.read"},
            401,
            (
                'error="invalid_token"',
                'resource_metadata="https://gateway.example.com/.well-known/oauth-protected-resource/att_tp/mcp"',
            ),
        ),
        (
            {"aud": "api://att-billing-mcp", "scp": "mcp.other"},
            403,
            (
                'error="insufficient_scope"',
                'scope="mcp.read"',
                'resource_metadata="https://gateway.example.com/.well-known/oauth-protected-resource/att_tp/mcp"',
            ),
        ),
    ],
)
async def test_audience_and_scope_denials_emit_www_authenticate_challenge(
    claims: dict[str, object],
    expected_status: int,
    expected_header_tokens: tuple[str, ...],
) -> None:
    server: Final = _make_true_passthrough_server(
        accepted_audiences=["api://att-billing-mcp"],
        required_scopes=["mcp.read"],
    )
    fake_settings: Final = SimpleNamespace()
    request: Final = _make_request()

    with (
        patch("litellm.proxy.auth.core.proxy_settings", return_value=fake_settings),
        patch("litellm.proxy.auth.jwt.verify", new_callable=AsyncMock, return_value=claims),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await MCPRequestHandler.validate_single_true_passthrough_server(
                server,
                raw_credential=_bearer("fake.jwt.token"),
                request=request,
            )

    assert exc_info.value.status_code == expected_status
    headers: Final = exc_info.value.headers or {}
    www_auth: Final = headers.get("WWW-Authenticate", "")
    assert www_auth.startswith("Bearer ")
    for token in expected_header_tokens:
        assert token in www_auth


@pytest.mark.asyncio
async def test_expired_proxy_exception_emits_www_authenticate_and_preserves_503() -> None:
    from litellm.proxy._types import ProxyException

    server: Final = _make_true_passthrough_server(accepted_audiences=["api://att-billing-mcp"])
    fake_settings: Final = SimpleNamespace()
    request: Final = _make_request()
    auth_header: Final = _bearer("fake.jwt.token")

    expired_err: Final = ProxyException(
        message="Token expired",
        type="auth_error",
        param=None,
        code=401,
    )
    with (
        patch("litellm.proxy.auth.core.proxy_settings", return_value=fake_settings),
        patch("litellm.proxy.auth.jwt.verify", new_callable=AsyncMock, side_effect=expired_err),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await MCPRequestHandler.validate_single_true_passthrough_server(
                server,
                raw_credential=auth_header,
                request=request,
            )

    assert exc_info.value.status_code == 401
    headers: Final = exc_info.value.headers or {}
    www_auth: Final = headers.get("WWW-Authenticate", "")
    assert 'error="invalid_token"' in www_auth
    assert 'resource_metadata="https://gateway.example.com/.well-known/oauth-protected-resource/att_tp/mcp"' in www_auth

    db_err: Final = ProxyException(
        message="Database unavailable",
        type="db_error",
        param=None,
        code=503,
    )
    with (
        patch("litellm.proxy.auth.core.proxy_settings", return_value=fake_settings),
        patch("litellm.proxy.auth.jwt.verify", new_callable=AsyncMock, side_effect=db_err),
    ):
        with pytest.raises(ProxyException) as db_exc_info:
            await MCPRequestHandler.validate_single_true_passthrough_server(
                server,
                raw_credential=auth_header,
                request=request,
            )
    assert str(db_exc_info.value.code) == "503"
