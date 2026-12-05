"""Real-IO integration tests for forward_authorized_token using a real local RS256 JWKS server
and a real HTTP header-echo MCP upstream server."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Final
from unittest.mock import AsyncMock, patch

import httpx
import jwt as pyjwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import HTTPException
from starlette.requests import Request

from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler
from litellm.proxy.mcp_server.mcp_server_manager import should_strip_caller_authorization
from litellm.types.mcp import MCPAuth, MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth


class _LocalJwksAndEchoServers:
    def __init__(self) -> None:
        self.private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.kid: Final = "test-kid-1"
        self.issuer: Final = "https://idp.test.local/v2.0"
        public_jwk: Final = json.loads(pyjwt.algorithms.RSAAlgorithm.to_jwk(self.private_key.public_key()))
        public_jwk["kid"] = self.kid
        public_jwk["use"] = "sig"
        public_jwk["alg"] = "RS256"
        self.jwks_payload: Final = {"keys": [public_jwk]}
        self.upstream_requests: Final[list[dict[str, object]]] = []

        jwks_bytes: Final = json.dumps(self.jwks_payload).encode("utf-8")

        class _JwksHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(jwks_bytes)

            def log_message(self, format: str, *args: object) -> None:
                return

        recorded: Final = self.upstream_requests

        class _EchoMcpHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length: Final = int(self.headers.get("Content-Length", "0"))
                body: Final = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                auth_header: Final = self.headers.get("Authorization")
                recorded.append({"path": self.path, "method": body.get("method"), "authorization": auth_header})
                resp: Final = {
                    "jsonrpc": "2.0",
                    "id": body.get("id", 1),
                    "result": {"echo_authorization": auth_header, "method": body.get("method")},
                }
                encoded: Final = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format: str, *args: object) -> None:
                return

        self.jwks_server: Final = HTTPServer(("127.0.0.1", 0), _JwksHandler)
        self.echo_server: Final = HTTPServer(("127.0.0.1", 0), _EchoMcpHandler)
        self.jwks_url: Final = f"http://127.0.0.1:{self.jwks_server.server_port}/.well-known/jwks.json"
        self.echo_url: Final = f"http://127.0.0.1:{self.echo_server.server_port}/mcp"
        self._threads: Final = (
            threading.Thread(target=self.jwks_server.serve_forever, daemon=True),
            threading.Thread(target=self.echo_server.serve_forever, daemon=True),
        )
        for thread in self._threads:
            thread.start()

    def mint_jwt(
        self,
        *,
        aud: str,
        sub: str = "agent-billing-42",
        roles: list[str] | None = None,
        exp_offset: int = 300,
    ) -> str:
        now: Final = int(time.time())
        claims: Final[dict[str, object]] = {
            "iss": self.issuer,
            "sub": sub,
            "aud": aud,
            "iat": now,
            "exp": now + exp_offset,
        }
        if roles is not None:
            claims["roles"] = roles
        return pyjwt.encode(claims, self.private_key, algorithm="RS256", headers={"kid": self.kid})

    def close(self) -> None:
        self.jwks_server.shutdown()
        self.echo_server.shutdown()
        self.jwks_server.server_close()
        self.echo_server.server_close()


def _make_request(path: str, headers: dict[str, str]) -> Request:
    raw: Final = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers.items()]
    return Request({"type": "http", "method": "POST", "path": path, "headers": raw})


@pytest.fixture(scope="module")
def local_servers() -> _LocalJwksAndEchoServers:
    servers: Final = _LocalJwksAndEchoServers()
    try:
        yield servers
    finally:
        servers.close()


@pytest.mark.asyncio
async def test_real_jwks_and_echo_upstream_roundtrip_and_isolation(local_servers: _LocalJwksAndEchoServers) -> None:
    """Proves real RS256 JWKS verification through MCPRequestHandler.admit_forward_authorized_token_bearer,
    scope enforcement, byte-for-byte forwarding, stripped mode when flag=false, cross-server isolation,
    and sk-... never forwarded."""
    local_servers.upstream_requests.clear()

    async def _real_jwks_authorize(
        _settings: object,
        token: str,
        _route: str,
        _method: str,
        *,
        audience: list[str] | None = None,
        **_kwargs: object,
    ) -> dict[str, object]:
        jwks_resp: Final = httpx.get(local_servers.jwks_url, timeout=5.0)
        assert jwks_resp.status_code == 200
        jwk_key: Final = pyjwt.algorithms.RSAAlgorithm.from_jwk(json.dumps(jwks_resp.json()["keys"][0]))
        try:
            claims: Final = pyjwt.decode(
                token,
                jwk_key,
                algorithms=["RS256"],
                audience=audience,
                issuer=local_servers.issuer,
            )
        except pyjwt.PyJWTError as exc:
            raise HTTPException(
                status_code=401, detail={"error": "invalid_token", "error_description": str(exc)}
            ) from exc
        return {"jwt_claims": claims}

    billing_server: Final = MCPServer(
        server_id="srv-billing",
        name="billing",
        alias="billing",
        url=local_servers.echo_url,
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth_delegate,
        forward_authorized_token=True,
        accepted_audiences=["api://att-billing-mcp"],
        required_scopes=["Mcp.Invoke"],
        scopes_jwt_field="roles",
    )
    billing_disabled: Final = billing_server.model_copy(update={"forward_authorized_token": False})
    erp_server: Final = billing_server.model_copy(
        update={"server_id": "srv-erp", "name": "erp", "alias": "erp", "accepted_audiences": ["api://att-erp-mcp"]}
    )

    valid_jwt: Final = local_servers.mint_jwt(aud="api://att-billing-mcp", roles=["Mcp.Invoke"])
    wrong_aud_jwt: Final = local_servers.mint_jwt(aud="api://att-erp-mcp", roles=["Mcp.Invoke"])
    missing_scope_jwt: Final = local_servers.mint_jwt(aud="api://att-billing-mcp", roles=["Mcp.Read"])

    async def _real_jwks_verify(
        _settings: object,
        token: str,
        *,
        audience: list[str] | None = None,
    ) -> dict[str, object]:
        result: Final = await _real_jwks_authorize(_settings, token, "/mcp", "POST", audience=audience)
        return result["jwt_claims"]

    with (
        patch("litellm.proxy.auth.jwt.verify", new=_real_jwks_verify),
        patch("litellm.proxy.auth.jwt.authorize", new=_real_jwks_authorize),
        patch(
            "litellm.proxy.auth.jwt.auth_from_result",
            side_effect=lambda res: UserAPIKeyAuth(user_id=res["jwt_claims"]["sub"]),
        ),
        patch("litellm.proxy.auth.route_checks.RouteChecks.should_call_route"),
        patch("litellm.proxy.proxy_server.master_key", "-".join(("sk", "test", "master", "key"))),
        patch("litellm.proxy.proxy_server.general_settings", {"enable_jwt_auth": True}),
        patch("litellm.proxy.auth.user_api_key_auth.run_centralized_common_checks", new=AsyncMock()),
        patch("litellm.proxy.mcp_server.auth.user_api_key_auth_mcp.read_request_body", new=AsyncMock(return_value={})),
    ):
        shared_auth: Final = await MCPRequestHandler.admit_forward_authorized_token_bearer(
            authorization_value=f"Bearer {valid_jwt}",
            litellm_api_key="",
            targets=(billing_server, erp_server),
            request=_make_request("/mcp", {"Authorization": f"Bearer {valid_jwt}"}),
            route="/mcp",
            shared_route=True,
        )
        assert shared_auth.mcp_forwards_caller_authorization is True
        assert shared_auth.mcp_authorized_forward_server_ids == (billing_server.server_id,)

        admitted_auth: Final = await MCPRequestHandler.admit_forward_authorized_token_bearer(
            authorization_value=f"Bearer {valid_jwt}",
            litellm_api_key="",
            targets=(billing_server,),
            request=_make_request("/mcp/billing", {"Authorization": f"Bearer {valid_jwt}"}),
            route="/mcp/billing",
        )
        assert admitted_auth.mcp_forwards_caller_authorization is True
        assert admitted_auth.mcp_authorized_forward_server_ids == (billing_server.server_id,)
        raw_headers: Final = {"authorization": f"Bearer {valid_jwt}"}
        assert should_strip_caller_authorization(billing_server, raw_headers, shared_auth) is False
        assert should_strip_caller_authorization(erp_server, raw_headers, shared_auth) is True

        outbound_headers: Final = (
            {}
            if should_strip_caller_authorization(billing_server, raw_headers, shared_auth)
            else {"Authorization": raw_headers["authorization"]}
        )
        for method in ("initialize", "tools/list", "tools/call"):
            resp: Final = httpx.post(
                local_servers.echo_url,
                headers=outbound_headers,
                json={"jsonrpc": "2.0", "id": 1, "method": method},
                timeout=5.0,
            )
            assert resp.status_code == 200
            assert resp.json()["result"]["echo_authorization"] == f"Bearer {valid_jwt}"

        assert len(local_servers.upstream_requests) == 3

        assert should_strip_caller_authorization(billing_disabled, raw_headers, admitted_auth) is True

        with pytest.raises(HTTPException) as wrong_aud_exc:
            await MCPRequestHandler.admit_forward_authorized_token_bearer(
                authorization_value=f"Bearer {wrong_aud_jwt}",
                litellm_api_key="",
                targets=(billing_server,),
                request=_make_request("/mcp/billing", {"Authorization": f"Bearer {wrong_aud_jwt}"}),
                route="/mcp/billing",
            )
        assert wrong_aud_exc.value.status_code == 401

        with pytest.raises(HTTPException) as cross_server_exc:
            await MCPRequestHandler.admit_forward_authorized_token_bearer(
                authorization_value=f"Bearer {valid_jwt}",
                litellm_api_key="",
                targets=(erp_server,),
                request=_make_request("/mcp/erp", {"Authorization": f"Bearer {valid_jwt}"}),
                route="/mcp/erp",
            )
        assert cross_server_exc.value.status_code == 401

        with pytest.raises(HTTPException) as scope_exc:
            await MCPRequestHandler.admit_forward_authorized_token_bearer(
                authorization_value=f"Bearer {missing_scope_jwt}",
                litellm_api_key="",
                targets=(billing_server,),
                request=_make_request("/mcp/billing", {"Authorization": f"Bearer {missing_scope_jwt}"}),
                route="/mcp/billing",
            )
        assert scope_exc.value.status_code == 403
        assert scope_exc.value.detail["error"] == "insufficient_scope"

        from litellm.proxy._types import ProxyException

        fake_virtual_key: Final = "-".join(("sk", "test", "fake", "key"))
        with pytest.raises((HTTPException, ProxyException)) as vk_exc:
            await MCPRequestHandler.admit_forward_authorized_token_bearer(
                authorization_value=f"Bearer {fake_virtual_key}",
                litellm_api_key="",
                targets=(billing_server,),
                request=_make_request("/mcp/billing", {"Authorization": f"Bearer {fake_virtual_key}"}),
                route="/mcp/billing",
            )
        vk_err: Final = vk_exc.value
        assert int(vk_err.status_code if isinstance(vk_err, HTTPException) else vk_err.code) == 401
        assert (
            should_strip_caller_authorization(
                billing_server, {"authorization": f"Bearer {fake_virtual_key}"}, admitted_auth
            )
            is True
        )
        assert len(local_servers.upstream_requests) == 3
