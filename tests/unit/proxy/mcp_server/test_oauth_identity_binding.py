import hashlib
import json
import secrets
import time
from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from fastapi import HTTPException
from jwt.algorithms import ECAlgorithm
from pydantic import ValidationError

from litellm.proxy._types import LiteLLM_MCPServerTable
from litellm.proxy.mcp_server.oauth_identity_binding import (
    RefreshOwnershipProven,
    RefreshTokenPresented,
    VerifiedRefreshToken,
    _discover_jwks_url,
    _fetch_issuer_jwks,
    _load_caller_principal,
    _load_stored_refresh_token,
    _select_signing_keys,
    current_binding_proof,
    enforce_oauth_identity_binding,
)
from litellm.types.mcp import MCPAuth, MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPOAuthIdentityBinding, MCPServer

ISSUER: Final = "https://idp.example.com"
AUDIENCE: Final = "litellm-client"
KID: Final = "test-key"

_PRIVATE_KEY: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_PRIVATE_PEM: Final = _PRIVATE_KEY.private_bytes(
    encoding=serialization.Encoding.PEM,
    format=serialization.PrivateFormat.PKCS8,
    encryption_algorithm=serialization.NoEncryption(),
)
_PUBLIC_JWK: Final = {
    **jwt.algorithms.RSAAlgorithm.to_jwk(_PRIVATE_KEY.public_key(), as_dict=True),
    "kid": KID,
    "alg": "RS256",
    "use": "sig",
}


def _sign_id_token(claims: Mapping[str, object]) -> str:
    payload: Final = {
        "iss": ISSUER,
        "aud": AUDIENCE,
        "exp": int(time.time()) + 300,
        "iat": int(time.time()),
        "nonce": "test-nonce",
        "sub": "upstream-user",
        **claims,
    }
    return jwt.encode(payload, _PRIVATE_PEM, algorithm="RS256", headers={"kid": KID})


async def _jwks_fetcher(_binding: MCPOAuthIdentityBinding) -> list[Mapping[str, object]]:
    return [_PUBLIC_JWK]


def _caller_loader(email: str | None):
    async def load(_user_id: str, _binding: MCPOAuthIdentityBinding) -> str | None:
        return email

    return load


def _stored_refresh_token_loader(refresh_token: str | None):
    async def load(_user_id: str, _server_id: str, _binding: MCPOAuthIdentityBinding) -> VerifiedRefreshToken | None:
        return VerifiedRefreshToken(refresh_token, "verified-binding") if refresh_token else None

    return load


def _server(mode: str = "enforce", **binding_overrides: object) -> MCPServer:
    return MCPServer(
        server_id="srv-1",
        name="srv-1",
        url="https://mcp.example.com",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth2,
        oauth_identity_binding=MCPOAuthIdentityBinding(
            mode=mode,
            issuer=ISSUER,
            audiences=[AUDIENCE],
            **binding_overrides,
        ),
    )


@pytest.mark.asyncio
async def test_fetch_issuer_jwks_fetches_and_caches_keys():
    binding: Final = _server(jwks_url="https://idp.example.com/jwks-cache").oauth_identity_binding
    assert binding is not None
    response: Final = MagicMock()
    response.json.return_value = {"keys": [_PUBLIC_JWK]}
    client: Final = MagicMock()
    client.get = AsyncMock(return_value=response)

    with patch(  # test-quality-ok: no HTTP dependency injection seam exists for JWKS fetching
        "litellm.proxy.mcp_server.oauth_identity_binding.get_async_httpx_client",
        return_value=client,
    ):
        first: Final = await _fetch_issuer_jwks(binding)
        second: Final = await _fetch_issuer_jwks(binding)

    assert first == second == [_PUBLIC_JWK]
    client.get.assert_awaited_once_with("https://idp.example.com/jwks-cache")


@pytest.mark.asyncio
async def test_fetch_issuer_jwks_rejects_malformed_document():
    binding: Final = _server(jwks_url="https://idp.example.com/jwks-invalid").oauth_identity_binding
    assert binding is not None
    response: Final = MagicMock()
    response.json.return_value = {}
    client: Final = MagicMock()
    client.get = AsyncMock(return_value=response)

    with patch(  # test-quality-ok: no HTTP dependency injection seam exists for JWKS fetching
        "litellm.proxy.mcp_server.oauth_identity_binding.get_async_httpx_client",
        return_value=client,
    ):
        with pytest.raises(TypeError, match="has no 'keys' array"):
            await _fetch_issuer_jwks(binding)


@pytest.mark.asyncio
async def test_discover_jwks_url_returns_provider_uri():
    response: Final = MagicMock()
    response.json.return_value = {"jwks_uri": "https://idp.example.com/jwks"}
    client: Final = MagicMock()
    client.get = AsyncMock(return_value=response)

    with patch(  # test-quality-ok: no HTTP dependency injection seam exists for OIDC discovery
        "litellm.proxy.mcp_server.oauth_identity_binding.get_async_httpx_client",
        return_value=client,
    ):
        result: Final = await _discover_jwks_url("https://idp.example.com/")

    assert result == "https://idp.example.com/jwks"
    client.get.assert_awaited_once_with("https://idp.example.com/.well-known/openid-configuration")


@pytest.mark.asyncio
async def test_discover_jwks_url_rejects_missing_provider_uri():
    response: Final = MagicMock()
    response.json.return_value = {}
    client: Final = MagicMock()
    client.get = AsyncMock(return_value=response)

    with patch(  # test-quality-ok: no HTTP dependency injection seam exists for OIDC discovery
        "litellm.proxy.mcp_server.oauth_identity_binding.get_async_httpx_client",
        return_value=client,
    ):
        with pytest.raises(ValueError, match="returned no jwks_uri"):
            await _discover_jwks_url("https://idp.example.com")


def test_select_signing_keys_returns_matching_keys_or_rejection():
    token: Final = _sign_id_token({"email": "alice@example.com", "email_verified": True})

    selected: Final = _select_signing_keys(token, [_PUBLIC_JWK])
    rejected: Final = _select_signing_keys(token, [])

    assert [key.key_id for key in selected] == [KID]
    assert rejected.code == "oauth_identity_binding_failed"


@pytest.mark.asyncio
async def test_load_caller_principal_supports_user_id_and_database_email():
    user_id_binding: Final = _server(caller_field="user_id").oauth_identity_binding
    assert user_id_binding is not None
    assert await _load_caller_principal("user-a", user_id_binding) == "user-a"

    with patch(  # test-quality-ok: caller loading is a lazy database boundary without injection
        "litellm.proxy.mcp_server.bridge_token_flow.load_active_user_by_id",
        new=AsyncMock(side_effect=["no_active_key", SimpleNamespace(user_email="alice@example.com")]),
    ):
        assert await _load_caller_principal("user-a", _server().oauth_identity_binding) is None
        assert await _load_caller_principal("user-a", _server().oauth_identity_binding) == "alice@example.com"


@pytest.mark.asyncio
async def test_load_stored_refresh_token_returns_credential_and_fails_closed():
    binding: Final = _server(caller_field="user_id", principal_claim="sub").oauth_identity_binding
    proof: Final = await current_binding_proof(binding, "user-a", "srv-1")
    get_credential: Final = AsyncMock(return_value={"refresh_token": "rt-1", "identity_binding_proof": proof})
    with (
        patch(  # test-quality-ok: stored-token loading is a lazy database boundary without injection
            "litellm.proxy.mcp_server.db.get_user_oauth_credential",
            new=get_credential,
        ),
        patch(  # test-quality-ok: stored-token loading is a lazy database boundary without injection
            "litellm.proxy.utils.get_prisma_client_or_throw",
            return_value="prisma",
        ),
    ):
        assert await _load_stored_refresh_token("user-a", "srv-1", binding) == VerifiedRefreshToken("rt-1", proof)
        get_credential.return_value = {"refresh_token": "rt-1"}
        assert await _load_stored_refresh_token("user-a", "srv-1", binding) is None

    with patch(  # test-quality-ok: stored-token loading is a lazy database boundary without injection
        "litellm.proxy.utils.get_prisma_client_or_throw",
        side_effect=RuntimeError("database unavailable"),
    ):
        assert await _load_stored_refresh_token("user-a", "srv-1", binding) is None


@pytest.mark.asyncio
async def test_matching_principal_passes():
    token: Final = _sign_id_token({"email": "Alice@Example.com", "email_verified": True})
    result: Final = await enforce_oauth_identity_binding(
        server=_server(),
        token_response={"access_token": "at", "id_token": token},
        litellm_user_id="user-a",
        grant_type="authorization_code",
        expected_nonce="test-nonce",
        refresh_ownership=None,
        jwks_fetcher=_jwks_fetcher,
        caller_principal_loader=_caller_loader("alice@example.com"),
    )
    assert result is not None


@pytest.mark.asyncio
async def test_mismatched_principal_rejected():
    token: Final = _sign_id_token({"email": "mallory@example.com", "email_verified": True})
    with pytest.raises(HTTPException) as exc_info:
        await enforce_oauth_identity_binding(
            server=_server(),
            token_response={"access_token": "at", "id_token": token},
            litellm_user_id="user-a",
            grant_type="authorization_code",
            expected_nonce="test-nonce",
            refresh_ownership=None,
            jwks_fetcher=_jwks_fetcher,
            caller_principal_loader=_caller_loader("alice@example.com"),
        )
    assert exc_info.value.status_code == 403
    assert exc_info.value.detail["error"] == "oauth_principal_mismatch"
    assert exc_info.value.detail["credential_stored"] is False


@pytest.mark.asyncio
async def test_missing_upstream_principal_rejected():
    token: Final = _sign_id_token({"email_verified": True})
    with pytest.raises(HTTPException) as exc_info:
        await enforce_oauth_identity_binding(
            server=_server(),
            token_response={"access_token": "at", "id_token": token},
            litellm_user_id="user-a",
            grant_type="authorization_code",
            expected_nonce="test-nonce",
            refresh_ownership=None,
            jwks_fetcher=_jwks_fetcher,
            caller_principal_loader=_caller_loader("alice@example.com"),
        )
    assert exc_info.value.detail["error"] == "oauth_identity_binding_failed"
    assert "no usable" in exc_info.value.detail["error_description"]


@pytest.mark.asyncio
async def test_jwks_fetch_failure_is_rejected():
    async def fail(_binding: MCPOAuthIdentityBinding) -> list[Mapping[str, object]]:
        raise RuntimeError("jwks unavailable")

    token: Final = _sign_id_token({"email": "alice@example.com", "email_verified": True})
    with pytest.raises(HTTPException) as exc_info:
        await enforce_oauth_identity_binding(
            server=_server(),
            token_response={"access_token": "at", "id_token": token},
            litellm_user_id="user-a",
            grant_type="authorization_code",
            expected_nonce="test-nonce",
            refresh_ownership=None,
            jwks_fetcher=fail,
            caller_principal_loader=_caller_loader("alice@example.com"),
        )
    assert exc_info.value.detail["error"] == "oauth_identity_binding_failed"
    assert "jwks unavailable" in exc_info.value.detail["error_description"]


@pytest.mark.asyncio
async def test_missing_signing_key_is_rejected():
    token: Final = _sign_id_token({"email": "alice@example.com", "email_verified": True})

    async def no_keys(_binding: MCPOAuthIdentityBinding) -> tuple[Mapping[str, object], ...]:
        return ()

    with pytest.raises(HTTPException) as exc_info:
        await enforce_oauth_identity_binding(
            server=_server(),
            token_response={"access_token": "at", "id_token": token},
            litellm_user_id="user-a",
            grant_type="authorization_code",
            expected_nonce="test-nonce",
            refresh_ownership=None,
            jwks_fetcher=no_keys,
            caller_principal_loader=_caller_loader("alice@example.com"),
        )
    assert exc_info.value.detail["error"] == "oauth_identity_binding_failed"
    assert "signing key" in exc_info.value.detail["error_description"]


@pytest.mark.asyncio
async def test_missing_caller_principal_is_rejected():
    token: Final = _sign_id_token({"email": "alice@example.com", "email_verified": True})
    with pytest.raises(HTTPException) as exc_info:
        await enforce_oauth_identity_binding(
            server=_server(),
            token_response={"access_token": "at", "id_token": token},
            litellm_user_id="user-a",
            grant_type="authorization_code",
            expected_nonce="test-nonce",
            refresh_ownership=None,
            jwks_fetcher=_jwks_fetcher,
            caller_principal_loader=_caller_loader(None),
        )
    assert exc_info.value.detail["error"] == "oauth_identity_binding_failed"
    assert "has no" in exc_info.value.detail["error_description"]


@pytest.mark.asyncio
async def test_refresh_without_id_token_requires_litellm_identity_for_presented_token():
    with pytest.raises(HTTPException) as exc_info:
        await enforce_oauth_identity_binding(
            server=_server(),
            token_response={"access_token": "at"},
            litellm_user_id=None,
            grant_type="refresh_token",
            refresh_ownership=RefreshTokenPresented("rt-1"),
            jwks_fetcher=_jwks_fetcher,
            caller_principal_loader=_caller_loader("alice@example.com"),
            stored_refresh_token_loader=_stored_refresh_token_loader("rt-1"),
        )
    assert exc_info.value.detail["error"] == "oauth_identity_binding_failed"
    assert "no resolvable LiteLLM user identity" in exc_info.value.detail["error_description"]


@pytest.mark.asyncio
async def test_user_id_principal_matching_uses_exact_comparison():
    token: Final = _sign_id_token({"sub": "user-a"})
    result: Final = await enforce_oauth_identity_binding(
        server=_server(principal_claim="sub", caller_field="user_id"),
        token_response={"access_token": "at", "id_token": token},
        litellm_user_id="user-a",
        grant_type="authorization_code",
        expected_nonce="test-nonce",
        refresh_ownership=None,
        jwks_fetcher=_jwks_fetcher,
        caller_principal_loader=_caller_loader("user-a"),
    )
    assert result is not None


@pytest.mark.asyncio
async def test_missing_id_token_rejected_on_authorization_code():
    with pytest.raises(HTTPException) as exc_info:
        await enforce_oauth_identity_binding(
            server=_server(),
            token_response={"access_token": "at"},
            litellm_user_id="user-a",
            grant_type="authorization_code",
            expected_nonce="test-nonce",
            refresh_ownership=None,
            jwks_fetcher=_jwks_fetcher,
            caller_principal_loader=_caller_loader("alice@example.com"),
        )
    assert exc_info.value.status_code == 403
    assert exc_info.value.detail["error"] == "oauth_identity_binding_failed"


@pytest.mark.asyncio
async def test_refresh_without_id_token_allowed_when_presented_token_matches_stored_credential():
    result: Final = await enforce_oauth_identity_binding(
        server=_server(),
        token_response={"access_token": "at"},
        litellm_user_id="user-a",
        grant_type="refresh_token",
        refresh_ownership=RefreshTokenPresented("rt-1"),
        jwks_fetcher=_jwks_fetcher,
        caller_principal_loader=_caller_loader("alice@example.com"),
        stored_refresh_token_loader=_stored_refresh_token_loader("rt-1"),
    )
    assert result is not None


@pytest.mark.asyncio
async def test_refresh_without_id_token_rejects_different_presented_token():
    with pytest.raises(HTTPException) as exc_info:
        await enforce_oauth_identity_binding(
            server=_server(),
            token_response={"access_token": "at"},
            litellm_user_id="user-a",
            grant_type="refresh_token",
            refresh_ownership=RefreshTokenPresented("rt-stolen"),
            jwks_fetcher=_jwks_fetcher,
            caller_principal_loader=_caller_loader("alice@example.com"),
            stored_refresh_token_loader=_stored_refresh_token_loader("rt-1"),
        )
    assert exc_info.value.status_code == 403
    assert exc_info.value.detail["error"] == "oauth_identity_binding_failed"


@pytest.mark.asyncio
async def test_refresh_without_id_token_rejects_missing_stored_token():
    with pytest.raises(HTTPException) as exc_info:
        await enforce_oauth_identity_binding(
            server=_server(),
            token_response={"access_token": "at"},
            litellm_user_id="user-a",
            grant_type="refresh_token",
            refresh_ownership=RefreshTokenPresented("rt-1"),
            jwks_fetcher=_jwks_fetcher,
            caller_principal_loader=_caller_loader("alice@example.com"),
            stored_refresh_token_loader=_stored_refresh_token_loader(None),
        )
    assert exc_info.value.status_code == 403
    assert exc_info.value.detail["error"] == "oauth_identity_binding_failed"


@pytest.mark.asyncio
async def test_identity_envelope_does_not_prove_upstream_binding():
    with pytest.raises(HTTPException) as error:
        await enforce_oauth_identity_binding(
            server=_server(),
            token_response={"access_token": "at"},
            litellm_user_id="user-a",
            grant_type="refresh_token",
            refresh_ownership=RefreshOwnershipProven(),
            jwks_fetcher=_jwks_fetcher,
            caller_principal_loader=_caller_loader("alice@example.com"),
        )
    assert error.value.status_code == 403


@pytest.mark.asyncio
async def test_refresh_without_id_token_rejects_without_ownership_proof():
    with pytest.raises(HTTPException) as exc_info:
        await enforce_oauth_identity_binding(
            server=_server(),
            token_response={"access_token": "at"},
            litellm_user_id="user-a",
            grant_type="refresh_token",
            refresh_ownership=None,
            jwks_fetcher=_jwks_fetcher,
            caller_principal_loader=_caller_loader("alice@example.com"),
            stored_refresh_token_loader=_stored_refresh_token_loader("rt-1"),
        )
    assert exc_info.value.status_code == 403
    assert exc_info.value.detail["error"] == "oauth_identity_binding_failed"


@pytest.mark.asyncio
async def test_refresh_with_mismatched_id_token_rejected():
    token: Final = _sign_id_token({"email": "mallory@example.com", "email_verified": True})
    with pytest.raises(HTTPException):
        await enforce_oauth_identity_binding(
            server=_server(),
            token_response={"access_token": "at", "id_token": token},
            litellm_user_id="user-a",
            grant_type="refresh_token",
            refresh_ownership=None,
            jwks_fetcher=_jwks_fetcher,
            caller_principal_loader=_caller_loader("alice@example.com"),
        )


@pytest.mark.asyncio
async def test_audit_mode_logs_but_does_not_reject(caplog):
    token: Final = _sign_id_token({"email": "mallory@example.com", "email_verified": True})
    result: Final = await enforce_oauth_identity_binding(
        server=_server(mode="audit"),
        token_response={"access_token": "at", "id_token": token},
        litellm_user_id="user-a",
        grant_type="authorization_code",
        refresh_ownership=None,
        jwks_fetcher=_jwks_fetcher,
        caller_principal_loader=_caller_loader("alice@example.com"),
    )
    assert result is None
    assert "oauth_principal_mismatch" in caplog.text
    assert "nonce" not in caplog.text


@pytest.mark.asyncio
async def test_unverified_email_rejected():
    token: Final = _sign_id_token({"email": "alice@example.com", "email_verified": False})
    with pytest.raises(HTTPException) as exc_info:
        await enforce_oauth_identity_binding(
            server=_server(),
            token_response={"access_token": "at", "id_token": token},
            litellm_user_id="user-a",
            grant_type="authorization_code",
            expected_nonce="test-nonce",
            refresh_ownership=None,
            jwks_fetcher=_jwks_fetcher,
            caller_principal_loader=_caller_loader("alice@example.com"),
        )
    assert exc_info.value.detail["error"] == "oauth_identity_binding_failed"


@pytest.mark.asyncio
async def test_wrong_issuer_rejected():
    payload: Final = {
        "iss": "https://evil.example.com",
        "aud": AUDIENCE,
        "exp": int(time.time()) + 300,
        "email": "alice@example.com",
        "email_verified": True,
    }
    token: Final = jwt.encode(payload, _PRIVATE_PEM, algorithm="RS256", headers={"kid": KID})
    with pytest.raises(HTTPException) as exc_info:
        await enforce_oauth_identity_binding(
            server=_server(),
            token_response={"access_token": "at", "id_token": token},
            litellm_user_id="user-a",
            grant_type="authorization_code",
            expected_nonce="test-nonce",
            refresh_ownership=None,
            jwks_fetcher=_jwks_fetcher,
            caller_principal_loader=_caller_loader("alice@example.com"),
        )
    assert exc_info.value.detail["error"] == "oauth_identity_binding_failed"


@pytest.mark.asyncio
async def test_no_litellm_identity_rejected():
    token: Final = _sign_id_token({"email": "alice@example.com", "email_verified": True})
    with pytest.raises(HTTPException) as exc_info:
        await enforce_oauth_identity_binding(
            server=_server(),
            token_response={"access_token": "at", "id_token": token},
            litellm_user_id=None,
            grant_type="authorization_code",
            expected_nonce="test-nonce",
            refresh_ownership=None,
            jwks_fetcher=_jwks_fetcher,
            caller_principal_loader=_caller_loader("alice@example.com"),
        )
    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_disabled_binding_is_noop():
    result: Final = await enforce_oauth_identity_binding(
        server=_server(mode="disabled"),
        token_response={"access_token": "at"},
        litellm_user_id=None,
        grant_type="authorization_code",
        expected_nonce="test-nonce",
        refresh_ownership=None,
        jwks_fetcher=_jwks_fetcher,
        caller_principal_loader=_caller_loader(None),
    )
    assert result is None


@pytest.mark.asyncio
async def test_no_binding_is_noop():
    server: Final = MCPServer(
        server_id="srv-2",
        name="srv-2",
        url="https://mcp.example.com",
        transport=MCPTransport.http,
    )
    result: Final = await enforce_oauth_identity_binding(
        server=server,
        token_response={"access_token": "at"},
        litellm_user_id=None,
        grant_type="authorization_code",
        expected_nonce="test-nonce",
        refresh_ownership=None,
        jwks_fetcher=_jwks_fetcher,
        caller_principal_loader=_caller_loader(None),
    )
    assert result is None


def test_identity_binding_requires_non_empty_audiences():
    with pytest.raises(ValidationError):
        MCPOAuthIdentityBinding(mode="enforce", issuer=ISSUER, audiences=[])
    with pytest.raises(ValidationError):
        MCPOAuthIdentityBinding(mode="enforce", issuer=ISSUER)


@pytest.mark.asyncio
async def test_wrong_audience_rejected():
    token: Final = _sign_id_token({"aud": "other-client", "email": "alice@example.com", "email_verified": True})
    with pytest.raises(HTTPException) as exc_info:
        await enforce_oauth_identity_binding(
            server=_server(),
            token_response={"access_token": "at", "id_token": token},
            litellm_user_id="user-a",
            grant_type="authorization_code",
            expected_nonce="test-nonce",
            refresh_ownership=None,
            jwks_fetcher=_jwks_fetcher,
            caller_principal_loader=_caller_loader("alice@example.com"),
        )
    assert exc_info.value.status_code == 403
    assert exc_info.value.detail["error"] == "oauth_identity_binding_failed"


@pytest.mark.asyncio
@pytest.mark.parametrize("nonce", [None, "another-login"])
async def test_authorization_code_rejects_missing_or_foreign_nonce(nonce):
    token = _sign_id_token({"email": "alice@example.com", "email_verified": True, "nonce": nonce})
    with pytest.raises(HTTPException) as error:
        await enforce_oauth_identity_binding(
            server=_server(),
            token_response={"access_token": "at", "id_token": token},
            litellm_user_id="user-a",
            grant_type="authorization_code",
            refresh_ownership=None,
            expected_nonce="this-login",
            jwks_fetcher=_jwks_fetcher,
            caller_principal_loader=_caller_loader("alice@example.com"),
        )
    assert error.value.status_code == 403
    assert error.value.detail["error"] == "oauth_identity_binding_failed"


@pytest.mark.asyncio
async def test_binding_proof_rejects_changed_user_or_policy():
    from litellm.proxy.mcp_server.oauth_identity_binding import credential_binding_matches

    binding = _server(caller_field="user_id", principal_claim="sub").oauth_identity_binding
    proof = await current_binding_proof(binding, "alice", "srv-1")
    credential = {"identity_binding_proof": proof}
    assert await credential_binding_matches(binding, "alice", "srv-1", credential)
    assert not await credential_binding_matches(binding, "bob", "srv-1", credential)
    assert not await credential_binding_matches(binding, "alice", "other-server", credential)
    changed = binding.model_copy(update={"audiences": ["different-client"]})
    assert not await credential_binding_matches(changed, "alice", "srv-1", credential)


@pytest.mark.parametrize("auth_type", [MCPAuth.oauth_delegate, MCPAuth.true_passthrough])
def test_identity_binding_rejects_modes_without_gateway_credential_custody(auth_type):
    with pytest.raises(ValidationError, match="gateway-managed per-user"):
        MCPServer(
            server_id="srv",
            name="srv",
            transport=MCPTransport.http,
            auth_type=auth_type,
            oauth_identity_binding=_server().oauth_identity_binding,
        )


@pytest.mark.asyncio
async def test_audit_matching_login_without_nonce_does_not_report_failure(caplog):
    token: Final = _sign_id_token({"email": "alice@example.com", "email_verified": True})
    result: Final = await enforce_oauth_identity_binding(
        server=_server(mode="audit"),
        token_response={"access_token": "at", "id_token": token},
        litellm_user_id="user-a",
        grant_type="authorization_code",
        refresh_ownership=None,
        jwks_fetcher=_jwks_fetcher,
        caller_principal_loader=_caller_loader("alice@example.com"),
    )
    assert result is None
    assert "oauth_identity_binding audit" not in caplog.text


def _unreachable_issuer() -> MagicMock:
    client: Final = MagicMock()
    client.get = AsyncMock(side_effect=AssertionError("pinned keys must not be fetched from the issuer"))
    return client


@pytest.mark.asyncio
async def test_inline_jwks_verify_the_id_token_without_asking_the_issuer_for_keys():
    token: Final = _sign_id_token({"email": "alice@example.com", "email_verified": True})
    issuer: Final = _unreachable_issuer()

    with patch(  # test-quality-ok: no HTTP dependency injection seam exists for JWKS fetching
        "litellm.proxy.mcp_server.oauth_identity_binding.get_async_httpx_client",
        return_value=issuer,
    ):
        proof: Final = await enforce_oauth_identity_binding(
            server=_server(jwks={"keys": [_PUBLIC_JWK]}),
            token_response={"access_token": "at", "id_token": token},
            litellm_user_id="user-a",
            grant_type="authorization_code",
            expected_nonce="test-nonce",
            refresh_ownership=None,
            caller_principal_loader=_caller_loader("alice@example.com"),
        )

    assert proof is not None
    issuer.get.assert_not_awaited()


@pytest.mark.asyncio
async def test_inline_jwks_reject_an_id_token_signed_by_a_key_that_is_not_pinned():
    token: Final = _sign_id_token({"email": "alice@example.com", "email_verified": True})
    another_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048).public_key()
    unpinned: Final = {**jwt.algorithms.RSAAlgorithm.to_jwk(another_key, as_dict=True), "kid": KID}

    with pytest.raises(HTTPException) as refused:
        await enforce_oauth_identity_binding(
            server=_server(jwks={"keys": [unpinned]}),
            token_response={"access_token": "at", "id_token": token},
            litellm_user_id="user-a",
            grant_type="authorization_code",
            expected_nonce="test-nonce",
            refresh_ownership=None,
            caller_principal_loader=_caller_loader("alice@example.com"),
        )

    assert refused.value.status_code == 403
    assert refused.value.detail["error"] == "oauth_identity_binding_failed"


_PRIVATE_JWK: Final = {**jwt.algorithms.RSAAlgorithm.to_jwk(_PRIVATE_KEY, as_dict=True), "kid": KID}
_SHARED_SECRET: Final = secrets.token_urlsafe(32)
_EC_PRIVATE_JWK: Final = {
    **jwt.algorithms.ECAlgorithm.to_jwk(ec.generate_private_key(ec.SECP256R1()), as_dict=True),
    "kid": "ec-key",
}


@pytest.mark.parametrize(
    ("policy", "reason"),
    [
        *(
            pytest.param(
                {"jwks": {"keys": [{**_PUBLIC_JWK, member: _PRIVATE_JWK[member]}]}}, "must be a public key", id=member
            )
            for member in ("d", "p", "q", "dp", "dq", "qi")
        ),
        pytest.param(
            {"jwks": {"keys": [{**_PUBLIC_JWK, "oth": [{"r": "AQAB", "d": "AQAB", "t": "AQAB"}]}]}},
            "must be a public key",
            id="oth",
        ),
        pytest.param({"jwks": {"keys": [_PUBLIC_JWK, _EC_PRIVATE_JWK]}}, "keys[1] must be a public key", id="ec-d"),
        pytest.param(
            {"jwks": {"keys": [{"kty": "oct", "kid": "shared", "k": _SHARED_SECRET}]}},
            "must be a public key",
            id="oct",
        ),
        pytest.param({"jwks": {"keys": [{"kty": "oct", "kid": "shared"}]}}, "must be a public key", id="oct-without-k"),
        pytest.param(
            {"jwks": {"keys": [{"kty": "RSA", "kid": "shared", "k": _SHARED_SECRET}]}},
            "must be a public key",
            id="k-under-another-kty",
        ),
        pytest.param(
            {"jwks": {"keys": [{name: value for name, value in _PUBLIC_JWK.items() if name != "kid"}]}},
            "needs a 'kid'",
            id="no-kid",
        ),
        pytest.param({"jwks": {"keys": [{**_PUBLIC_JWK, "kid": ""}]}}, "needs a 'kid'", id="empty-kid"),
        pytest.param({"jwks": {"keys": [{**_PUBLIC_JWK, "kid": 7}]}}, "needs a 'kid'", id="numeric-kid"),
        pytest.param({"jwks": {"keys": [{**_PUBLIC_JWK, "alg": "none"}]}}, "not a valid JWK", id="alg-none"),
        pytest.param({"jwks": {"keys": [{**_PUBLIC_JWK, "alg": ["RS256"]}]}}, "not a valid JWK", id="alg-not-a-name"),
        pytest.param(
            {"jwks": {"keys": [{"kty": "RSA", "kid": KID, "e": _PUBLIC_JWK["e"]}]}}, "not a valid JWK", id="no-modulus"
        ),
        pytest.param({"jwks": {"keys": [{"kty": "unknown", "kid": KID}]}}, "not a valid JWK", id="unknown-kty"),
        pytest.param({"jwks": {"keys": [_PRIVATE_PEM.decode()]}}, "non-empty 'keys' array", id="pem-instead-of-jwk"),
        pytest.param({"jwks": {"keys": []}}, "non-empty 'keys' array", id="no-keys"),
        pytest.param({"jwks": _PRIVATE_JWK}, "non-empty 'keys' array", id="a-key-instead-of-a-set"),
        pytest.param({"jwks": _PRIVATE_PEM.decode()}, "non-empty 'keys' array", id="pem-instead-of-a-set"),
        pytest.param(
            {"jwks": {"keys": [_PUBLIC_JWK]}, "jwks_url": "https://idp.example.com/jwks"},
            "either jwks or jwks_url",
            id="both-key-sources",
        ),
    ],
)
def test_identity_binding_refuses_inline_jwks_that_are_not_pinned_public_keys(policy, reason):
    with pytest.raises(ValidationError) as refused:
        _server(**policy)

    rendered: Final = f"{refused.value}{refused.value.errors()}"
    assert reason in rendered
    secret_values: Final = (
        *(_PRIVATE_JWK[member] for member in ("d", "p", "q", "dp", "dq", "qi")),
        _EC_PRIVATE_JWK["d"],
        _SHARED_SECRET,
        *_PRIVATE_PEM.decode().splitlines()[1:-1],
    )
    assert not any(value[-16:] in rendered for value in secret_values)


@pytest.mark.parametrize(
    ("binding", "failing_field"),
    [
        pytest.param({"mode": "enforce", "issuer": ISSUER}, "audiences", id="no-audiences"),
        pytest.param({"mode": "enforce", "audiences": [AUDIENCE]}, "issuer", id="no-issuer"),
        pytest.param({"mode": "sometimes", "issuer": ISSUER, "audiences": [AUDIENCE]}, "mode", id="unknown-mode"),
        pytest.param(
            {"issuer": ISSUER, "audiences": [AUDIENCE], "jwks_url": "https://idp.example.com/jwks"},
            "jwks",
            id="jwks-and-jwks-url",
        ),
    ],
)
@pytest.mark.parametrize(
    "load",
    [
        pytest.param(MCPOAuthIdentityBinding.model_validate, id="binding"),
        pytest.param(
            lambda binding: MCPServer(
                server_id="srv-1", name="srv-1", transport=MCPTransport.http, oauth_identity_binding=binding
            ),
            id="config-server",
        ),
        pytest.param(
            lambda binding: LiteLLM_MCPServerTable.model_validate(
                {"server_id": "srv-1", "transport": MCPTransport.http, "oauth_identity_binding": binding}
            ),
            id="stored-row",
        ),
    ],
)
def test_identity_binding_validation_errors_never_carry_the_submitted_binding(
    binding: Mapping[str, object], failing_field: str, load: Callable[[Mapping[str, object]], object]
) -> None:
    with pytest.raises(ValidationError) as refused:
        load({**binding, "jwks": {"keys": [_PRIVATE_JWK]}})

    rendered: Final = f"{refused.value}{refused.value.errors()}{refused.value.json()}"
    assert not any(_PRIVATE_JWK[member][-16:] in rendered for member in ("d", "p", "q", "dp", "dq", "qi"))
    assert failing_field in (error["loc"][-1] for error in refused.value.errors())


def test_identity_binding_keeps_only_the_public_keys_of_the_inline_jwks_it_was_given():
    ec_public: Final = {
        **jwt.algorithms.ECAlgorithm.to_jwk(ec.generate_private_key(ec.SECP256R1()).public_key(), as_dict=True),
        "kid": "ec-key",
    }

    binding: Final = _server(
        jwks={"keys": [_PUBLIC_JWK, ec_public], "retired_keys": [_PRIVATE_JWK]}
    ).oauth_identity_binding

    assert binding is not None
    assert binding.model_dump(mode="json")["jwks"] == {"keys": [_PUBLIC_JWK, ec_public]}


def _user_id_binding(**policy: object) -> MCPOAuthIdentityBinding:
    return MCPOAuthIdentityBinding(
        **{
            "mode": "enforce",
            "issuer": ISSUER,
            "audiences": [AUDIENCE],
            "principal_claim": "sub",
            "caller_field": "user_id",
            **policy,
        }
    )


def test_identity_binding_saved_without_inline_jwks_loads_back():
    saved: Final = _user_id_binding(jwks_url="https://idp.example.com/jwks").model_dump(mode="json")

    assert saved["jwks"] is None
    assert MCPOAuthIdentityBinding.model_validate(saved).jwks is None


def _proof_stored_before_inline_jwks(policy: Mapping[str, object], user_id: str, server_id: str) -> str:
    stored_policy: Final = {
        "mode": "enforce",
        "issuer": ISSUER,
        "jwks_url": None,
        "audiences": [AUDIENCE],
        "principal_claim": "sub",
        "caller_field": "user_id",
        "require_email_verified": True,
        **policy,
    }
    payload: Final = json.dumps(("oidc-nonce-v1", server_id, user_id, user_id, stored_policy), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "policy",
    [
        {},
        {"jwks_url": "https://idp.example.com/jwks"},
        {"mode": "audit", "audiences": [AUDIENCE, "second-client"], "require_email_verified": False},
    ],
)
async def test_binding_proof_stored_before_inline_jwks_still_matches(policy):
    proof: Final = await current_binding_proof(_user_id_binding(**policy), "alice", "srv-1")

    assert proof == _proof_stored_before_inline_jwks(policy, "alice", "srv-1")


@pytest.mark.asyncio
async def test_adding_or_rotating_inline_jwks_keeps_the_stored_binding_proof():
    rotated_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048).public_key()
    rotated: Final = {**jwt.algorithms.RSAAlgorithm.to_jwk(rotated_key, as_dict=True), "kid": "rotated"}
    stored: Final = _proof_stored_before_inline_jwks({}, "alice", "srv-1")

    for jwks in ({"keys": [_PUBLIC_JWK]}, {"keys": [rotated]}, {"keys": [_PUBLIC_JWK, rotated]}):
        assert await current_binding_proof(_user_id_binding(jwks=jwks), "alice", "srv-1") == stored


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changed",
    [
        {"mode": "audit"},
        {"issuer": "https://another-idp.example.com"},
        {"jwks_url": "https://idp.example.com/another-jwks"},
        {"audiences": ["another-client"]},
        {"principal_claim": "preferred_username"},
        {"caller_field": "user_email"},
        {"require_email_verified": False},
    ],
)
async def test_every_binding_policy_field_still_invalidates_the_stored_proof(changed):
    from litellm.proxy.mcp_server.oauth_identity_binding import credential_binding_matches

    binding: Final = _user_id_binding(jwks_url="https://idp.example.com/jwks")
    edited: Final = _user_id_binding(**{"jwks_url": "https://idp.example.com/jwks", **changed})
    credential: Final = {"identity_binding_proof": await current_binding_proof(binding, "alice", "srv-1")}
    load_alice: Final = _caller_loader("alice")

    assert await credential_binding_matches(binding, "alice", "srv-1", credential, load_alice)
    assert not await credential_binding_matches(edited, "alice", "srv-1", credential, load_alice)


_SECOND_RSA_KEY: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_UNPINNED_RSA_KEY: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_EC_KEY: Final = ec.generate_private_key(ec.SECP256R1())


def _public_jwk(private_key: rsa.RSAPrivateKey | ec.EllipticCurvePrivateKey, kid: str = KID) -> dict[str, object]:
    algorithm: Final = jwt.algorithms.RSAAlgorithm if isinstance(private_key, rsa.RSAPrivateKey) else ECAlgorithm
    return {**algorithm.to_jwk(private_key.public_key(), as_dict=True), "kid": kid}


def _token_signed_by(
    private_key: rsa.RSAPrivateKey | ec.EllipticCurvePrivateKey, kid: str | None = KID, **claims: object
) -> str:
    now: Final = int(time.time())
    payload: Final = {
        "iss": ISSUER,
        "aud": AUDIENCE,
        "exp": now + 300,
        "iat": now,
        "nonce": "test-nonce",
        "sub": "user-a",
        **claims,
    }
    algorithm: Final = "RS256" if isinstance(private_key, rsa.RSAPrivateKey) else "ES256"
    return jwt.encode(payload, private_key, algorithm=algorithm, headers={"kid": kid} if kid else None)


async def _sign_in_outcome(token: str, keys: list[dict[str, object]], source: str) -> str:
    jwks_url: Final = f"https://idp.example.com/jwks-{secrets.token_hex(8)}"
    response: Final = MagicMock()
    response.json.return_value = {"keys": keys}
    issuer: Final = MagicMock()
    issuer.get = AsyncMock(return_value=response)
    policy: Final = {"jwks": {"keys": keys}} if source == "pinned" else {"jwks_url": jwks_url}
    with patch(  # test-quality-ok: no HTTP dependency injection seam exists for JWKS fetching
        "litellm.proxy.mcp_server.oauth_identity_binding.get_async_httpx_client",
        return_value=issuer,
    ):
        try:
            proof: Final = await enforce_oauth_identity_binding(
                server=_server(principal_claim="sub", caller_field="user_id", **policy),
                token_response={"access_token": "at", "id_token": token},
                litellm_user_id="user-a",
                grant_type="authorization_code",
                expected_nonce="test-nonce",
                refresh_ownership=None,
            )
        except HTTPException as refused:
            return f"{refused.status_code} {refused.detail['error']}: {refused.detail['error_description']}"
    assert proof
    return "accepted"


_KEY_SOURCES: Final = pytest.mark.parametrize("source", ["pinned", "jwks_url"])


@pytest.mark.asyncio
@_KEY_SOURCES
async def test_keys_sharing_a_kid_are_each_tried_and_an_unlisted_key_is_refused_like_a_single_wrong_key(source):
    both: Final = [_public_jwk(_PRIVATE_KEY), _public_jwk(_SECOND_RSA_KEY)]
    single_wrong_key: Final = await _sign_in_outcome(
        _token_signed_by(_UNPINNED_RSA_KEY), [_public_jwk(_PRIVATE_KEY)], source
    )

    assert await _sign_in_outcome(_token_signed_by(_PRIVATE_KEY), both, source) == "accepted"
    assert await _sign_in_outcome(_token_signed_by(_SECOND_RSA_KEY), both, source) == "accepted"
    assert single_wrong_key.startswith("403 oauth_identity_binding_failed: ")
    assert await _sign_in_outcome(_token_signed_by(_UNPINNED_RSA_KEY), both, source) == single_wrong_key


@pytest.mark.asyncio
@_KEY_SOURCES
@pytest.mark.parametrize("signer", [_PRIVATE_KEY, _EC_KEY], ids=["rs256-token", "es256-token"])
@pytest.mark.parametrize("ec_first", [False, True])
async def test_keys_of_different_types_sharing_a_kid_verify_the_token_their_type_can(source, signer, ec_first):
    keys: Final = [_public_jwk(_PRIVATE_KEY), _public_jwk(_EC_KEY)]

    assert await _sign_in_outcome(_token_signed_by(signer), keys[::-1] if ec_first else keys, source) == "accepted"


@pytest.mark.asyncio
@_KEY_SOURCES
async def test_no_key_sharing_the_kid_fits_the_token_is_refused_like_a_single_wrong_key(source):
    single_wrong_key: Final = await _sign_in_outcome(
        _token_signed_by(_UNPINNED_RSA_KEY), [_public_jwk(_PRIVATE_KEY)], source
    )
    two_ec_keys: Final = [_public_jwk(_EC_KEY), _public_jwk(ec.generate_private_key(ec.SECP256R1()))]

    assert await _sign_in_outcome(_token_signed_by(_PRIVATE_KEY), two_ec_keys, source) == single_wrong_key


@pytest.mark.asyncio
@_KEY_SOURCES
async def test_a_key_that_verifies_the_signature_decides_the_outcome_before_later_keys_sharing_its_kid(source):
    another_audience: Final = _token_signed_by(_PRIVATE_KEY, aud="another-client")
    alone: Final = await _sign_in_outcome(another_audience, [_public_jwk(_PRIVATE_KEY)], source)
    single_wrong_key: Final = await _sign_in_outcome(
        _token_signed_by(_UNPINNED_RSA_KEY), [_public_jwk(_PRIVATE_KEY)], source
    )

    followed_by_other_keys: Final = await _sign_in_outcome(
        another_audience, [_public_jwk(_PRIVATE_KEY), _public_jwk(_EC_KEY), _public_jwk(_SECOND_RSA_KEY)], source
    )

    assert alone not in ("accepted", single_wrong_key)
    assert followed_by_other_keys == alone


@pytest.mark.asyncio
@_KEY_SOURCES
async def test_token_without_a_kid_is_checked_against_the_first_key_only(source):
    keys: Final = [_public_jwk(_PRIVATE_KEY), _public_jwk(_SECOND_RSA_KEY)]
    single_wrong_key: Final = await _sign_in_outcome(
        _token_signed_by(_UNPINNED_RSA_KEY), [_public_jwk(_PRIVATE_KEY)], source
    )

    assert await _sign_in_outcome(_token_signed_by(_PRIVATE_KEY, kid=None), keys, source) == "accepted"
    assert await _sign_in_outcome(_token_signed_by(_SECOND_RSA_KEY, kid=None), keys, source) == single_wrong_key


@pytest.mark.asyncio
@_KEY_SOURCES
async def test_keys_with_distinct_kids_only_verify_tokens_naming_their_own_kid(source):
    keys: Final = [_public_jwk(_PRIVATE_KEY, "first"), _public_jwk(_SECOND_RSA_KEY, "second")]
    single_wrong_key: Final = await _sign_in_outcome(
        _token_signed_by(_UNPINNED_RSA_KEY), [_public_jwk(_PRIVATE_KEY)], source
    )

    assert await _sign_in_outcome(_token_signed_by(_PRIVATE_KEY, "first"), keys, source) == "accepted"
    assert await _sign_in_outcome(_token_signed_by(_SECOND_RSA_KEY, "second"), keys, source) == "accepted"
    assert await _sign_in_outcome(_token_signed_by(_PRIVATE_KEY, "second"), keys, source) == single_wrong_key
    assert "not found in the issuer's JWKS" in await _sign_in_outcome(
        _token_signed_by(_PRIVATE_KEY, "retired"), keys, source
    )


@pytest.mark.asyncio
async def test_fetched_key_that_cannot_be_loaded_does_not_hide_a_usable_key_sharing_its_kid():
    unusable: Final = {"kty": "RSA", "kid": KID, "e": "AQAB"}

    assert (
        await _sign_in_outcome(_token_signed_by(_PRIVATE_KEY), [unusable, _public_jwk(_PRIVATE_KEY)], "jwks_url")
        == "accepted"
    )


_REFUSED: Final = "403 oauth_identity_binding_failed: "
_WRONG_TYPE_FOR_THE_TOKEN: Final = pytest.mark.parametrize(
    ("key_owner", "signer"), [(_PRIVATE_KEY, _EC_KEY), (_EC_KEY, _PRIVATE_KEY)], ids=["es256-token", "rs256-token"]
)


@pytest.mark.asyncio
async def test_unloadable_key_and_a_key_of_another_type_sharing_the_kid_refuse_the_token():
    unusable: Final = {"kty": "RSA", "kid": KID, "e": "AQAB"}

    single_wrong_key: Final = await _sign_in_outcome(
        _token_signed_by(_UNPINNED_RSA_KEY), [_public_jwk(_PRIVATE_KEY)], "jwks_url"
    )

    outcome: Final = await _sign_in_outcome(
        _token_signed_by(_EC_KEY), [unusable, _public_jwk(_PRIVATE_KEY)], "jwks_url"
    )

    assert outcome.startswith(_REFUSED)
    assert outcome == single_wrong_key


@pytest.mark.asyncio
@_KEY_SOURCES
@_WRONG_TYPE_FOR_THE_TOKEN
async def test_single_key_of_another_type_than_the_token_algorithm_refuses_the_token(source, key_owner, signer):
    another_key_of_its_type: Final = (
        _UNPINNED_RSA_KEY if isinstance(key_owner, rsa.RSAPrivateKey) else ec.generate_private_key(ec.SECP256R1())
    )
    single_wrong_key: Final = await _sign_in_outcome(
        _token_signed_by(another_key_of_its_type), [_public_jwk(key_owner)], source
    )

    outcome: Final = await _sign_in_outcome(_token_signed_by(signer), [_public_jwk(key_owner)], source)

    assert outcome.startswith(_REFUSED)
    assert outcome == single_wrong_key


@pytest.mark.asyncio
@_WRONG_TYPE_FOR_THE_TOKEN
async def test_audit_mode_logs_a_key_of_another_type_than_the_token_algorithm_without_raising(
    caplog, key_owner, signer
):
    with caplog.at_level("WARNING"):
        result: Final = await enforce_oauth_identity_binding(
            server=_server(
                mode="audit", principal_claim="sub", caller_field="user_id", jwks={"keys": [_public_jwk(key_owner)]}
            ),
            token_response={"access_token": "at", "id_token": _token_signed_by(signer)},
            litellm_user_id="user-a",
            grant_type="authorization_code",
            expected_nonce="test-nonce",
            refresh_ownership=None,
        )

    assert result is None
    assert "oauth_identity_binding audit" in caplog.text
    assert "oauth_identity_binding_failed" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "unusable",
    [{"kty": "oct", "kid": KID}, {"kty": "RSA", "kid": KID, "e": "AQAB"}, {"kty": "unknown", "kid": KID}],
    ids=["symmetric-without-k", "rsa-without-modulus", "unknown-kty"],
)
async def test_single_fetched_key_that_cannot_be_loaded_refuses_the_token_as_an_invalid_signing_key(unusable):
    unreadable_token: Final = await _sign_in_outcome("not-a-jwt", [_public_jwk(_PRIVATE_KEY)], "jwks_url")
    single_wrong_key: Final = await _sign_in_outcome(
        _token_signed_by(_UNPINNED_RSA_KEY), [_public_jwk(_PRIVATE_KEY)], "jwks_url"
    )

    outcome: Final = await _sign_in_outcome(_token_signed_by(_PRIVATE_KEY), [unusable], "jwks_url")

    assert outcome.startswith(_REFUSED)
    assert outcome == unreadable_token
    assert outcome != single_wrong_key


@pytest.mark.asyncio
async def test_single_fetched_symmetric_key_refuses_the_token():
    shared_secret: Final = {"kty": "oct", "kid": KID, "k": secrets.token_urlsafe(32)}

    outcome: Final = await _sign_in_outcome(_token_signed_by(_PRIVATE_KEY), [shared_secret], "jwks_url")

    assert outcome.startswith(_REFUSED)


def _pyjwt_refusal(token: str, private_key: rsa.RSAPrivateKey) -> str:
    with pytest.raises(jwt.InvalidTokenError) as refused:
        jwt.decode(token, private_key.public_key(), algorithms=["RS256"], issuer=ISSUER, audience=AUDIENCE)
    return str(refused.value)


@pytest.mark.asyncio
@_KEY_SOURCES
@pytest.mark.parametrize("pinned", [1, 2], ids=["one-key", "two-keys-sharing-the-kid"])
async def test_no_key_verifying_the_signature_is_reported_like_any_other_id_token_validation_failure(source, pinned):
    keys: Final = [_public_jwk(_PRIVATE_KEY), _public_jwk(_SECOND_RSA_KEY)][:pinned]
    another_audience: Final = _token_signed_by(_PRIVATE_KEY, aud="another-client")
    wrong_signature: Final = _token_signed_by(_UNPINNED_RSA_KEY)
    audience_refusal: Final = await _sign_in_outcome(another_audience, keys, source)

    signature_refusal: Final = await _sign_in_outcome(wrong_signature, keys, source)

    assert _pyjwt_refusal(another_audience, _PRIVATE_KEY) in audience_refusal
    assert signature_refusal == audience_refusal.replace(
        _pyjwt_refusal(another_audience, _PRIVATE_KEY), _pyjwt_refusal(wrong_signature, _PRIVATE_KEY)
    )


async def _fetched_set_outcome(keys: list[object], mode: str, kid: str | None = None) -> str | None:
    async def fetched(_binding: MCPOAuthIdentityBinding) -> list[object]:
        return keys

    try:
        result: Final = await enforce_oauth_identity_binding(
            server=_server(mode=mode, principal_claim="sub", caller_field="user_id"),
            token_response={"access_token": "at", "id_token": _token_signed_by(_PRIVATE_KEY, kid=kid)},
            litellm_user_id="user-a",
            grant_type="authorization_code",
            expected_nonce="test-nonce",
            refresh_ownership=None,
            jwks_fetcher=fetched,
        )
    except HTTPException as refused:
        return f"{refused.status_code} {refused.detail['error']}: {refused.detail['error_description']}"
    return "accepted" if result else result


_NOT_A_JWK: Final = pytest.mark.parametrize("entry", ["notadict", None], ids=["string", "null"])


@pytest.mark.asyncio
@_NOT_A_JWK
@pytest.mark.parametrize("followed_by_a_good_key", [False, True])
async def test_fetched_entry_that_is_not_a_jwk_object_refuses_the_token_as_an_invalid_signing_key(
    entry, followed_by_a_good_key
):
    unreadable_token: Final = await _sign_in_outcome("not-a-jwt", [_public_jwk(_PRIVATE_KEY)], "jwks_url")
    keys: Final = [entry, _public_jwk(_PRIVATE_KEY)] if followed_by_a_good_key else [entry]

    assert await _fetched_set_outcome(keys, "enforce") == unreadable_token


@pytest.mark.asyncio
@_NOT_A_JWK
async def test_fetched_entry_that_is_not_a_jwk_object_after_the_first_key_does_not_affect_a_token_without_a_kid(entry):
    assert await _fetched_set_outcome([_public_jwk(_PRIVATE_KEY), entry], "enforce") == "accepted"


@pytest.mark.asyncio
@_NOT_A_JWK
@pytest.mark.parametrize("followed_by_a_good_key", [False, True])
async def test_audit_mode_does_not_raise_on_a_fetched_entry_that_is_not_a_jwk_object(
    caplog, entry, followed_by_a_good_key
):
    keys: Final = [entry, _public_jwk(_PRIVATE_KEY)] if followed_by_a_good_key else [entry]

    with caplog.at_level("WARNING"):
        assert await _fetched_set_outcome(keys, "audit") is None

    assert "oauth_identity_binding audit" in caplog.text


_AROUND_THE_NAMED_KEY: Final = pytest.mark.parametrize(
    "keys",
    [[_public_jwk(_PRIVATE_KEY), None], [_public_jwk(_PRIVATE_KEY), "x"], [None, _public_jwk(_PRIVATE_KEY)]],
    ids=["null-after", "string-after", "null-before"],
)


@pytest.mark.asyncio
@_AROUND_THE_NAMED_KEY
async def test_fetched_entries_that_are_not_jwk_objects_do_not_hide_the_key_the_token_names(keys):
    alone: Final = await _fetched_set_outcome([_public_jwk(_PRIVATE_KEY)], "enforce", KID)

    assert alone == "accepted"
    assert await _fetched_set_outcome(keys, "enforce", KID) == alone


@pytest.mark.asyncio
async def test_fetched_set_of_only_entries_that_are_not_jwk_objects_holds_no_key_the_token_names():
    empty_set: Final = await _fetched_set_outcome([], "enforce", KID)
    another_kid: Final = await _fetched_set_outcome([_public_jwk(_PRIVATE_KEY, "another")], "enforce", KID)

    outcome: Final = await _fetched_set_outcome([None, "x"], "enforce", KID)

    assert empty_set.startswith(_REFUSED)
    assert outcome == empty_set == another_kid


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "keys",
    [
        [_public_jwk(_PRIVATE_KEY), None],
        [_public_jwk(_PRIVATE_KEY), "x"],
        [None, _public_jwk(_PRIVATE_KEY)],
        [None, "x"],
    ],
    ids=["null-after", "string-after", "null-before", "no-jwk-objects"],
)
async def test_audit_mode_does_not_raise_on_entries_that_are_not_jwk_objects_for_a_token_naming_a_kid(keys):
    assert await _fetched_set_outcome(keys, "audit", KID) is None
