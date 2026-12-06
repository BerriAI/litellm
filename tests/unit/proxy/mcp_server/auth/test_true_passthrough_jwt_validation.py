"""Unit tests for stateless JWT validation on ``true_passthrough`` MCP servers."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException, Request

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler
from litellm.types.mcp import MCPAuth, MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer


def _bearer(token: str) -> str:
    return " ".join(("Bearer", token))


def _make_request(path: str = "/mcp/att_tp") -> Request:
    return Request(
        {
            "type": "http",
            "method": "POST",
            "scheme": "https",
            "server": ("gateway.example.com", 443),
            "path": path,
            "headers": [(b"host", b"gateway.example.com")],
            "query_string": b"",
        }
    )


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


class TestTruePassthroughJwtValidation:
    @pytest.mark.asyncio
    async def test_unconfigured_true_passthrough_skips_jwt_verification(self) -> None:
        server = _make_true_passthrough_server()
        with patch("litellm.proxy.auth.jwt.verify", new_callable=AsyncMock) as mock_verify:
            result = await MCPRequestHandler._validate_true_passthrough_jwt_if_configured(
                targets=(server,),
                oauth2_headers=None,
            )
        assert result is None
        mock_verify.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_configured_true_passthrough_rejects_missing_or_opaque_token(self) -> None:
        server = _make_true_passthrough_server(accepted_audiences=["api://att-billing-mcp"])

        with pytest.raises(HTTPException) as missing_exc:
            await MCPRequestHandler._validate_true_passthrough_jwt_if_configured(
                targets=(server,),
                oauth2_headers=None,
            )
        assert missing_exc.value.status_code == 401

        with pytest.raises(HTTPException) as opaque_exc:
            await MCPRequestHandler._validate_true_passthrough_jwt_if_configured(
                targets=(server,),
                oauth2_headers={"Authorization": "Bearer opaque-non-jwt-token"},
            )
        assert opaque_exc.value.status_code == 401

    @pytest.mark.asyncio
    async def test_configured_true_passthrough_rejects_failed_assertion_verification(self) -> None:
        server = _make_true_passthrough_server(accepted_audiences=["api://att-billing-mcp"])
        fake_settings = SimpleNamespace()

        with (
            patch("litellm.proxy.auth.core.proxy_settings", return_value=fake_settings),
            patch(
                "litellm.proxy.auth.jwt.verify",
                new_callable=AsyncMock,
                side_effect=Exception("Validation fails: Audience doesn't match"),
            ) as mock_verify,
        ):
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler._validate_true_passthrough_jwt_if_configured(
                    targets=(server,),
                    oauth2_headers={"Authorization": "Bearer fake.jwt.token"},
                )
        assert exc_info.value.status_code == 401
        mock_verify.assert_awaited_once_with(
            fake_settings,
            "fake.jwt.token",
            audience=["api://att-billing-mcp"],
        )

    @pytest.mark.asyncio
    async def test_configured_true_passthrough_enforces_required_scopes_and_custom_claim(self) -> None:
        server = _make_true_passthrough_server(
            accepted_audiences=["api://att-billing-mcp"],
            required_scopes=["Mcp.Invoke"],
            scopes_jwt_field="roles",
        )
        fake_settings = SimpleNamespace()

        with (
            patch("litellm.proxy.auth.core.proxy_settings", return_value=fake_settings),
            patch(
                "litellm.proxy.auth.jwt.verify",
                new_callable=AsyncMock,
                return_value={"aud": "api://att-billing-mcp", "roles": ["Other.Role"]},
            ),
        ):
            with pytest.raises(HTTPException) as missing_scope_exc:
                await MCPRequestHandler._validate_true_passthrough_jwt_if_configured(
                    targets=(server,),
                    oauth2_headers={"Authorization": "Bearer fake.jwt.token"},
                )
        assert missing_scope_exc.value.status_code == 403

        with (
            patch("litellm.proxy.auth.core.proxy_settings", return_value=fake_settings),
            patch(
                "litellm.proxy.auth.jwt.verify",
                new_callable=AsyncMock,
                return_value={"aud": "api://att-billing-mcp", "roles": ["Mcp.Invoke"]},
            ),
        ):
            await MCPRequestHandler._validate_true_passthrough_jwt_if_configured(
                targets=(server,),
                oauth2_headers={"Authorization": "Bearer fake.jwt.token"},
            )

    @pytest.mark.asyncio
    async def test_scopes_only_true_passthrough_uses_proxy_jwt_verify(self) -> None:
        server = _make_true_passthrough_server(
            accepted_audiences=None,
            required_scopes=["mcp:read"],
            scopes_jwt_field="scp",
        )
        fake_settings = SimpleNamespace()

        with (
            patch("litellm.proxy.auth.core.proxy_settings", return_value=fake_settings),
            patch(
                "litellm.proxy.auth.jwt.verify",
                new_callable=AsyncMock,
                return_value={"scp": "mcp:read mcp:write"},
            ) as mock_verify,
        ):
            result = await MCPRequestHandler._validate_true_passthrough_jwt_if_configured(
                targets=(server,),
                oauth2_headers={"Authorization": "Bearer fake.jwt.token"},
            )
        assert result is None
        mock_verify.assert_awaited_once_with(fake_settings, "fake.jwt.token", audience=None)

    @pytest.mark.asyncio
    async def test_per_server_header_precedence_blocks_unchecked_token_smuggling(self) -> None:
        server = _make_true_passthrough_server(
            name="att_tp",
            accepted_audiences=["api://att-billing-mcp"],
            required_scopes=["Mcp.Invoke"],
            scopes_jwt_field="roles",
        )
        fake_settings = SimpleNamespace()

        async def _fake_verify(_settings: object, token: str, *, audience: object = None) -> dict[str, object]:
            assert audience == ["api://att-billing-mcp"]
            if token == "good.jwt.token":
                return {"aud": "api://att-billing-mcp", "roles": ["Mcp.Invoke"]}
            return {"aud": "api://att-billing-mcp", "roles": ["Wrong.Role"]}

        with (
            patch("litellm.proxy.auth.core.proxy_settings", return_value=fake_settings),
            patch("litellm.proxy.auth.jwt.verify", side_effect=_fake_verify),
        ):
            with pytest.raises(HTTPException) as per_server_exc:
                await MCPRequestHandler._validate_true_passthrough_jwt_if_configured(
                    targets=(server,),
                    mcp_server_auth_headers={"att_tp": {"Authorization": "Bearer bad.jwt.token"}},
                    oauth2_headers={"Authorization": "Bearer good.jwt.token"},
                )
            assert per_server_exc.value.status_code == 403

            with pytest.raises(HTTPException) as mcp_auth_exc:
                await MCPRequestHandler._validate_true_passthrough_jwt_if_configured(
                    targets=(server,),
                    mcp_auth_header="Bearer bad.jwt.token",
                    oauth2_headers={"Authorization": "Bearer good.jwt.token"},
                )
            assert mcp_auth_exc.value.status_code == 403

            with pytest.raises(HTTPException) as per_server_non_auth_exc:
                await MCPRequestHandler._validate_true_passthrough_jwt_if_configured(
                    targets=(server,),
                    mcp_server_auth_headers={"att_tp": {"X-Custom-Header": "value"}},
                    mcp_auth_header="Bearer good.jwt.token",
                    oauth2_headers={"Authorization": "Bearer bad.jwt.token"},
                )
            assert per_server_non_auth_exc.value.status_code == 403

    @pytest.mark.asyncio
    async def test_prepare_upstream_client_enforces_true_passthrough_jwt_gate_on_untargeted_mcp(self) -> None:
        from fastapi import Request

        from litellm.proxy.mcp_server.mcp_context import mcp_active_http_request
        from litellm.proxy.mcp_server.upstream import prepare_upstream_client

        server: Final = _make_true_passthrough_server(
            name="att_tp",
            accepted_audiences=["api://att-billing-mcp"],
            required_scopes=["Mcp.Invoke"],
            scopes_jwt_field="roles",
        )
        request: Final = _make_request()
        assert isinstance(request, Request)
        req_tok: Final = mcp_active_http_request.set(request)
        try:
            with pytest.raises(HTTPException) as exc_info:
                await prepare_upstream_client(
                    server,
                    provider=MagicMock(),
                    root_path="",
                    mcp_auth_header={"Authorization": _bearer("opaque-non-jwt")},
                    extra_headers={"Authorization": _bearer("good.jwt.token")},
                    protocol_version="2025-03-26",
                )
        finally:
            mcp_active_http_request.reset(req_tok)
        assert exc_info.value.status_code == 401
        www_auth: Final = (exc_info.value.headers or {}).get("WWW-Authenticate", "")
        assert 'error="invalid_token"' in www_auth
        assert "resource_metadata=" in www_auth

    @pytest.mark.asyncio
    async def test_jwks_outage_503_is_preserved(self) -> None:
        server = _make_true_passthrough_server(accepted_audiences=["api://att-billing-mcp"])
        fake_settings = SimpleNamespace()

        with (
            patch("litellm.proxy.auth.core.proxy_settings", return_value=fake_settings),
            patch(
                "litellm.proxy.auth.jwt.verify",
                new_callable=AsyncMock,
                side_effect=HTTPException(status_code=503, detail="JWKS unreachable"),
            ),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler._validate_true_passthrough_jwt_if_configured(
                    targets=(server,),
                    oauth2_headers={"Authorization": "Bearer fake.jwt.token"},
                )
        assert exc_info.value.status_code == 503

    @pytest.mark.asyncio
    async def test_process_mcp_request_returns_empty_user_auth_after_stateless_validation(self) -> None:
        server: Final = _make_true_passthrough_server(
            name="att_tp",
            accepted_audiences=["api://att-billing-mcp"],
            required_scopes=["Mcp.Invoke"],
            scopes_jwt_field="roles",
        )
        fake_settings: Final = SimpleNamespace()
        auth_header: Final = _bearer("fake.jwt.token")
        scope: Final = {
            "type": "http",
            "method": "POST",
            "path": "/mcp/att_tp",
            "headers": [(b"authorization", auth_header.encode())],
            "query_string": b"",
            "client": ("127.0.0.1", 12345),
        }
        manager: Final = MagicMock()
        manager.get_mcp_server_by_name.return_value = server

        with (
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager", manager),
            patch("litellm.proxy.auth.core.proxy_settings", return_value=fake_settings),
            patch(
                "litellm.proxy.auth.jwt.verify",
                new_callable=AsyncMock,
                return_value={"aud": "api://att-billing-mcp", "roles": ["Mcp.Invoke"]},
            ) as mock_verify,
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
            ) as mock_litellm_auth,
        ):
            (
                user_auth,
                mcp_auth_header,
                _,
                mcp_server_auth_headers,
                oauth2_headers,
                _,
            ) = await MCPRequestHandler.process_mcp_request(scope)

        mock_verify.assert_awaited_once()
        mock_litellm_auth.assert_not_awaited()
        assert user_auth.user_id is None
        assert user_auth.team_id is None
        assert oauth2_headers == {"Authorization": auth_header}
        assert mcp_auth_header is None
        assert mcp_server_auth_headers == {}

    @pytest.mark.asyncio
    async def test_mixed_auth_targets_with_litellm_key_still_enforce_true_passthrough_jwt_gate(self) -> None:
        tp_server: Final = _make_true_passthrough_server(
            server_id="tp-1",
            name="att_tp",
            accepted_audiences=["api://att-billing-mcp"],
            required_scopes=["Mcp.Invoke"],
            scopes_jwt_field="roles",
        )
        other_server: Final = MCPServer(
            server_id="other-1",
            name="other_srv",
            alias="other_srv",
            url="https://other.example.com/mcp",
            transport=MCPTransport.http,
            auth_type=MCPAuth.none,
        )
        servers_by_name: Final = {"att_tp": tp_server, "other_srv": other_server}
        manager: Final = MagicMock()
        manager.get_mcp_server_by_name.side_effect = lambda name, client_ip=None: servers_by_name.get(name)

        fake_virtual_key: Final = "-".join(("sk", "test", "fake", "key"))
        opaque_header: Final = _bearer("opaque-non-jwt")
        scope: Final = {
            "type": "http",
            "method": "POST",
            "path": "/mcp",
            "headers": [
                (b"x-litellm-api-key", fake_virtual_key.encode()),
                (b"x-mcp-servers", b"att_tp,other_srv"),
                (b"x-mcp-att_tp-authorization", opaque_header.encode()),
            ],
            "query_string": b"",
            "client": ("127.0.0.1", 12345),
        }

        with (
            patch("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager", manager),
            patch(
                "litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.user_api_key_auth",
                new_callable=AsyncMock,
                return_value=UserAPIKeyAuth(
                    api_key=fake_virtual_key,
                    user_id="u1",
                    team_id="t1",
                ),
            ),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await MCPRequestHandler.process_mcp_request(scope)
        assert exc_info.value.status_code == 401


def test_empty_x_mcp_auth_falls_back_to_authorization_header() -> None:
    server: Final = _make_true_passthrough_server(accepted_audiences=["api://att-billing-mcp"])
    resolved: Final = MCPRequestHandler._resolve_true_passthrough_server_token(
        server,
        mcp_auth_header="",
        mcp_server_auth_headers=None,
        oauth2_headers={"Authorization": "Bearer fake.jwt.token"},
    )
    assert resolved == "Bearer fake.jwt.token"


@pytest.mark.asyncio
async def test_missing_token_emits_www_authenticate_resource_metadata_challenge() -> None:
    from fastapi import Request

    server: Final = _make_true_passthrough_server(
        name="att_tp",
        accepted_audiences=["api://att-billing-mcp"],
    )
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "scheme": "https",
            "server": ("gateway.example.com", 443),
            "path": "/mcp/att_tp",
            "headers": [(b"host", b"gateway.example.com")],
            "query_string": b"",
        }
    )
    with pytest.raises(HTTPException) as exc_info:
        await MCPRequestHandler._validate_true_passthrough_jwt_if_configured(
            targets=(server,),
            request=request,
        )
    assert exc_info.value.status_code == 401
    www_auth: Final = (exc_info.value.headers or {}).get("WWW-Authenticate", "")
    assert "resource_metadata=" in www_auth
    assert "/.well-known/oauth-protected-resource" in www_auth
    assert 'error="invalid_token"' not in www_auth


@pytest.mark.asyncio
async def test_openapi_true_passthrough_validates_final_selected_x_mcp_auth_token() -> None:
    from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager, resolve_openapi_tool_auth

    server: Final = _make_true_passthrough_server(
        name="att_openapi",
        accepted_audiences=["api://att-billing-mcp"],
        required_scopes=["Mcp.Invoke"],
    ).model_copy(update={"alias": "att_openapi"})
    manager: Final = MCPServerManager()
    under_scoped_token: Final = ".".join(("under", "scoped", "token"))
    outer_token: Final = ".".join(("outer", "valid", "token"))
    under_scoped_header: Final = " ".join(("Bearer", under_scoped_token))
    outer_header: Final = " ".join(("Bearer", outer_token))
    auth_result: Final = resolve_openapi_tool_auth(
        mcp_server=server,
        mcp_auth_header=under_scoped_header,
        mcp_server_auth_headers={"att_openapi": {"x-custom-header": "1"}},
        raw_headers={"authorization": outer_header},
        user_api_key_auth=None,
    )
    openapi_forwarded_headers: Final = auth_result[1]
    upstream_credential: Final = auth_result[2]

    async def _fake_verify(
        _settings: object,
        token: str,
        *,
        audience: list[str] | None = None,
    ) -> dict[str, object]:
        del audience
        if token == under_scoped_token:
            return {"sub": "agent-1", "aud": "api://att-billing-mcp", "scp": "Mcp.Read"}
        return {"sub": "agent-1", "aud": "api://att-billing-mcp", "scp": "Mcp.Invoke"}

    with (
        patch("litellm.proxy.auth.core.proxy_settings", return_value=object()),
        patch("litellm.proxy.auth.jwt.verify", new=_fake_verify),
        pytest.raises(HTTPException) as exc_info,
    ):
        await manager.resolve_openapi_upstream_auth(
            mcp_server=server,
            oauth2_headers={"Authorization": outer_header},
            raw_headers={"authorization": outer_header},
            mcp_auth_header=upstream_credential,
            user_api_key_auth=None,
            forwarded_headers=openapi_forwarded_headers,
        )

    assert exc_info.value.status_code == 403
    assert exc_info.value.detail["error"] == "insufficient_scope"


@pytest.mark.asyncio
async def test_openapi_true_passthrough_rejects_unforwarded_oauth2_header_when_no_auth_forwarded() -> None:
    from fastapi import Request

    from litellm.proxy.mcp_server.mcp_context import mcp_active_http_request
    from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager

    server: Final = _make_true_passthrough_server(
        name="att_openapi",
        accepted_audiences=["api://att-billing-mcp"],
        required_scopes=["Mcp.Invoke"],
    ).model_copy(update={"alias": "att_openapi"})
    manager: Final = MCPServerManager()
    outer_header: Final = _bearer("outer.valid.token")
    request: Final = _make_request("/mcp/att_openapi")
    assert isinstance(request, Request)
    req_tok: Final = mcp_active_http_request.set(request)
    try:
        with pytest.raises(HTTPException) as exc_info:
            await manager.resolve_openapi_upstream_auth(
                mcp_server=server,
                oauth2_headers={"Authorization": outer_header},
                raw_headers={},
                mcp_auth_header=None,
                user_api_key_auth=None,
                forwarded_headers={"x-custom": "1"},
            )
    finally:
        mcp_active_http_request.reset(req_tok)

    assert exc_info.value.status_code == 401
    www_auth: Final = (exc_info.value.headers or {}).get("WWW-Authenticate", "")
    assert "resource_metadata=" in www_auth


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("claims", "expected_status", "expected_error", "expected_scope_attr"),
    [
        (
            {"sub": "agent-1", "aud": "api://wrong-mcp", "scp": "Mcp.Invoke"},
            401,
            'error="invalid_token"',
            None,
        ),
        (
            {"sub": "agent-1", "aud": "api://att-billing-mcp", "scp": "Mcp.Read"},
            403,
            'error="insufficient_scope"',
            'scope="Mcp.Invoke"',
        ),
    ],
)
async def test_audience_and_scope_denials_emit_www_authenticate_challenge(
    claims: dict[str, object],
    expected_status: int,
    expected_error: str,
    expected_scope_attr: str | None,
) -> None:
    from fastapi import Request

    server: Final = _make_true_passthrough_server(
        name="att_tp",
        accepted_audiences=["api://att-billing-mcp"],
        required_scopes=["Mcp.Invoke"],
    )
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "scheme": "https",
            "server": ("gateway.example.com", 443),
            "path": "/mcp/att_tp",
            "headers": [(b"host", b"gateway.example.com")],
            "query_string": b"",
        }
    )

    async def _fake_verify(
        _settings: object,
        _token: str,
        *,
        audience: list[str] | None = None,
    ) -> dict[str, object]:
        del audience
        return claims

    with (
        patch("litellm.proxy.auth.core.proxy_settings", return_value=object()),
        patch("litellm.proxy.auth.jwt.verify", new=_fake_verify),
        pytest.raises(HTTPException) as exc_info,
    ):
        await MCPRequestHandler.validate_single_true_passthrough_server(
            server,
            raw_credential="Bearer fake.jwt.token",
            request=request,
        )

    assert exc_info.value.status_code == expected_status
    www_auth: Final = (exc_info.value.headers or {}).get("WWW-Authenticate", "")
    assert expected_error in www_auth
    assert "resource_metadata=" in www_auth
    assert "/.well-known/oauth-protected-resource" in www_auth
    if expected_scope_attr is not None:
        assert expected_scope_attr in www_auth


@pytest.mark.asyncio
async def test_expired_proxy_exception_emits_www_authenticate_and_preserves_503() -> None:
    from litellm.proxy._types import ProxyException

    server: Final = _make_true_passthrough_server(accepted_audiences=["api://att-billing-mcp"])
    fake_settings: Final = SimpleNamespace()
    request: Final = _make_request()
    auth_header: Final = " ".join(("Bearer", "fake.jwt.token"))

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
    assert 'resource_metadata="https://gateway.example.com/.well-known/oauth-protected-resource/mcp/att_tp"' in www_auth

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
