"""
Tests for the MCPJWTSigner built-in guardrail.

Tests cover:
  - RSA key generation and loading
  - JWT signing and JWKS format
  - Claim building (sub, act, scope)
  - Hook fires for call_mcp_tool, skips other call types
  - get_mcp_jwt_signer() singleton pattern
"""

import base64
import logging
import datetime
import json
import pathlib
import time
from collections.abc import Callable, Iterator, Mapping
from typing import Any, Dict, Final, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import jwt
import pytest
import respx
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, rsa

import litellm
from litellm._logging import redact_secrets
from litellm.types.guardrails import Guardrail

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_user_api_key_dict(
    user_id: str = "user-123",
    team_id: str = "team-abc",
    user_email: str = "user@example.com",
    end_user_id: Optional[str] = None,
) -> MagicMock:
    mock = MagicMock()
    mock.user_id = user_id
    mock.team_id = team_id
    mock.user_email = user_email
    mock.end_user_id = end_user_id
    mock.org_id = None
    mock.token = None
    mock.api_key = None
    # Explicit None so MagicMock doesn't auto-create a truthy proxy attribute
    mock.jwt_claims = None
    return mock


def _decode_unverified(token: str) -> Dict[str, Any]:
    return jwt.decode(token, options={"verify_signature": False})


# ---------------------------------------------------------------------------
# Import target (inline so we can reset the singleton between tests)
# ---------------------------------------------------------------------------


def _make_signer(*, default_on: bool = True, **kwargs: Any):
    from litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer.mcp_jwt_signer import (
        MCPJWTSigner,
    )

    signer = MCPJWTSigner(
        guardrail_name="test-jwt-signer",
        event_hook="pre_mcp_call",
        default_on=default_on,
        **kwargs,
    )
    litellm.logging_callback_manager.add_litellm_callback(signer)
    return signer


# ---------------------------------------------------------------------------
# Key generation tests
# ---------------------------------------------------------------------------


def test_auto_generates_rsa_keypair():
    """MCPJWTSigner auto-generates an RSA-2048 keypair when env var is unset."""
    signer = _make_signer()
    assert signer._private_key is not None
    assert signer._public_key is not None
    assert signer._kid is not None and len(signer._kid) == 16


def test_kid_is_deterministic():
    """Two signers built from the same key have the same kid."""
    signer1 = _make_signer()
    private_pem = signer1._private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.TraditionalOpenSSL,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")

    with patch.dict("os.environ", {"MCP_JWT_SIGNING_KEY": private_pem}):
        signer2 = _make_signer()

    assert signer1._kid == signer2._kid


def test_load_key_from_env_var():
    """MCPJWTSigner loads a user-provided RSA key from the env var."""
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.TraditionalOpenSSL,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")

    with patch.dict("os.environ", {"MCP_JWT_SIGNING_KEY": pem}):
        signer = _make_signer()

    assert signer._kid is not None


# ---------------------------------------------------------------------------
# JWKS tests
# ---------------------------------------------------------------------------


def test_get_jwks_format():
    """get_jwks() returns a valid JWKS dict with RSA fields."""
    signer = _make_signer()
    jwks = signer.get_jwks()

    assert "keys" in jwks
    assert len(jwks["keys"]) == 1
    key = jwks["keys"][0]

    assert key["kty"] == "RSA"
    assert key["alg"] == "RS256"
    assert key["use"] == "sig"
    assert key["kid"] == signer._kid
    assert "n" in key and len(key["n"]) > 0
    assert "e" in key and key["e"] == "AQAB"  # 65537 in base64url


def test_jwks_public_key_can_verify_signed_jwt():
    """A JWT signed by MCPJWTSigner can be verified using the JWKS public key."""
    signer = _make_signer(issuer="https://litellm.example.com", audience="mcp")
    now = int(time.time())
    claims = {
        "iss": "https://litellm.example.com",
        "aud": "mcp",
        "iat": now,
        "exp": now + 300,
    }

    token = jwt.encode(claims, signer._private_key, algorithm="RS256")

    # Reconstruct public key from JWKS
    jwks = signer.get_jwks()
    key_data = jwks["keys"][0]
    n = int.from_bytes(base64.urlsafe_b64decode(key_data["n"] + "=="), byteorder="big")
    e = int.from_bytes(base64.urlsafe_b64decode(key_data["e"] + "=="), byteorder="big")
    from cryptography.hazmat.primitives.asymmetric.rsa import RSAPublicNumbers

    pub_key = RSAPublicNumbers(e=e, n=n).public_key()

    decoded = jwt.decode(
        token,
        pub_key,
        algorithms=["RS256"],
        audience="mcp",
        issuer="https://litellm.example.com",
    )
    assert decoded["iss"] == "https://litellm.example.com"


# ---------------------------------------------------------------------------
# Claim building tests
# ---------------------------------------------------------------------------


def test_build_claims_standard_fields():
    """_build_claims() populates iss, aud, iat, exp, nbf."""
    signer = _make_signer(issuer="https://litellm.example.com", audience="mcp", ttl_seconds=300)
    user_dict = _make_user_api_key_dict()
    data = {"mcp_tool_name": "get_weather"}

    claims = signer._build_claims(user_dict, data)

    assert claims["iss"] == "https://litellm.example.com"
    assert claims["aud"] == "mcp"
    assert "iat" in claims
    assert "exp" in claims
    assert claims["exp"] - claims["iat"] == 300
    assert "nbf" in claims


def test_build_claims_identity():
    """_build_claims() sets sub from user_id and act from team_id (RFC 8693)."""
    signer = _make_signer()
    user_dict = _make_user_api_key_dict(user_id="user-xyz", team_id="team-eng")
    data: Dict[str, Any] = {}

    claims = signer._build_claims(user_dict, data)

    assert claims["sub"] == "user-xyz"
    assert claims["act"]["sub"] == "team-eng"
    assert claims["email"] == "user@example.com"


def test_build_claims_scope_with_tool():
    """_build_claims() encodes tool-specific scope when mcp_tool_name is set."""
    signer = _make_signer()
    user_dict = _make_user_api_key_dict()
    data = {"mcp_tool_name": "search_web"}

    claims = signer._build_claims(user_dict, data)

    scopes = set(claims["scope"].split())
    assert "mcp:tools/call" in scopes
    assert "mcp:tools/search_web:call" in scopes
    # Tool-call JWTs must NOT carry mcp:tools/list — least-privilege
    assert "mcp:tools/list" not in scopes


def test_build_claims_scope_without_tool():
    """_build_claims() emits only mcp:tools/list when no specific tool is called."""
    signer = _make_signer()
    user_dict = _make_user_api_key_dict()
    data: Dict[str, Any] = {}

    claims = signer._build_claims(user_dict, data)

    scopes = set(claims["scope"].split())
    assert "mcp:tools/list" in scopes
    # List-only JWTs must NOT carry mcp:tools/call — least-privilege
    assert "mcp:tools/call" not in scopes
    # No per-tool call scope when no tool name was given
    assert not any(s.endswith(":call") for s in scopes)


def test_build_claims_act_fallback_to_litellm_proxy():
    """_build_claims() falls back to 'litellm-proxy' when team_id and org_id are absent."""
    signer = _make_signer()
    user_dict = _make_user_api_key_dict()
    user_dict.team_id = None
    user_dict.org_id = None

    claims = signer._build_claims(user_dict, {})

    assert claims["act"]["sub"] == "litellm-proxy"


def test_build_claims_sub_fallback_to_token_hash():
    """_build_claims() sets sub to an apikey: hash when user_id is absent."""
    signer = _make_signer()
    user_dict = _make_user_api_key_dict(user_id="")
    user_dict.user_id = None
    user_dict.token = "sk-test-api-key-abc123"

    claims = signer._build_claims(user_dict, {})

    assert claims["sub"].startswith("apikey:")
    assert len(claims["sub"]) == len("apikey:") + 16  # sha256 hex[:16]


def test_build_claims_sub_fallback_to_litellm_proxy_when_no_token():
    """_build_claims() falls back to 'litellm-proxy' when user_id and token are both absent."""
    signer = _make_signer()
    user_dict = _make_user_api_key_dict(user_id="")
    user_dict.user_id = None
    user_dict.token = None
    user_dict.api_key = None

    claims = signer._build_claims(user_dict, {})

    assert claims["sub"] == "litellm-proxy"


def test_init_raises_on_zero_ttl():
    """MCPJWTSigner raises ValueError when ttl_seconds is 0."""
    with pytest.raises(ValueError, match="ttl_seconds must be > 0"):
        _make_signer(ttl_seconds=0)


def test_init_raises_on_negative_ttl():
    """MCPJWTSigner raises ValueError when ttl_seconds is negative."""
    with pytest.raises(ValueError, match="ttl_seconds must be > 0"):
        _make_signer(ttl_seconds=-60)


def test_jwks_max_age_persistent_key():
    """jwks_max_age is 3600 when key loaded from env var."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa as crsa

    private_key = crsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.TraditionalOpenSSL,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")

    with patch.dict("os.environ", {"MCP_JWT_SIGNING_KEY": pem}):
        signer = _make_signer()

    assert signer.jwks_max_age == 3600


def test_jwks_max_age_auto_generated_key():
    """jwks_max_age is 300 for auto-generated (ephemeral) keys."""
    signer = _make_signer()
    assert signer.jwks_max_age == 300


# ---------------------------------------------------------------------------
# Hook dispatch tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hook_fires_for_call_mcp_tool():
    """async_pre_call_hook() injects Authorization header for call_mcp_tool."""
    signer = _make_signer(issuer="https://litellm.example.com", audience="mcp")
    user_dict = _make_user_api_key_dict()
    data = {"mcp_tool_name": "do_thing"}

    result = await signer.async_pre_call_hook(
        user_api_key_dict=user_dict,
        cache=MagicMock(),
        data=data,
        call_type="call_mcp_tool",
    )

    assert isinstance(result, dict)
    assert "extra_headers" in result
    assert result["extra_headers"]["Authorization"].startswith("Bearer ")


@pytest.mark.asyncio
async def test_hook_skips_non_mcp_call_types():
    """async_pre_call_hook() leaves data unchanged for non-MCP call types."""
    signer = _make_signer()
    user_dict = _make_user_api_key_dict()
    data = {"messages": [{"role": "user", "content": "hello"}]}

    for call_type in ("completion", "acompletion", "embedding"):
        original_data = {**data}
        result = await signer.async_pre_call_hook(
            user_api_key_dict=user_dict,
            cache=MagicMock(),
            data=original_data,
            call_type=call_type,  # type: ignore[arg-type]
        )
        assert "extra_headers" not in (result or {}), f"extra_headers should not be set for {call_type}"


@pytest.mark.asyncio
async def test_hook_signs_list_mcp_tools():
    """async_pre_call_hook() signs JWT for list_mcp_tools with list scope."""
    signer = _make_signer(issuer="https://litellm.example.com", audience="mcp", ttl_seconds=300)
    user_dict = _make_user_api_key_dict(user_id="alice", team_id="backend")
    data = {"mcp_tool_name": "should_be_cleared", "extra_headers": {}}

    result = await signer.async_pre_call_hook(
        user_api_key_dict=user_dict,
        cache=MagicMock(),
        data=data,
        call_type="list_mcp_tools",
    )

    assert isinstance(result, dict)
    assert "extra_headers" in result
    assert result["extra_headers"]["Authorization"].startswith("Bearer ")
    token = result["extra_headers"]["Authorization"].removeprefix("Bearer ")
    decoded = _decode_unverified(token)
    scopes = set(decoded["scope"].split())
    assert "mcp:tools/list" in scopes
    # List-only JWTs must NOT carry mcp:tools/call — least-privilege
    assert "mcp:tools/call" not in scopes


@pytest.mark.asyncio
async def test_hook_leaves_the_tool_catalog_scan_untouched():
    """A list_mcp_tools payload without an extra_headers bag is the tools/list description scan, not an
    upstream request to sign: the tool name must survive for the content guardrails that run after the signer."""
    signer = _make_signer(issuer="https://litellm.example.com", audience="mcp", ttl_seconds=300)
    user_dict = _make_user_api_key_dict(user_id="alice", team_id="backend")
    data = {"mcp_tool_name": "search", "mcp_tool_description": "Search the notes"}

    result = await signer.async_pre_call_hook(
        user_api_key_dict=user_dict,
        cache=MagicMock(),
        data=data,
        call_type="list_mcp_tools",
    )

    assert isinstance(result, dict)
    assert result["mcp_tool_name"] == "search"
    assert result["mcp_tool_description"] == "Search the notes"
    assert "extra_headers" not in result


@pytest.mark.asyncio
async def test_signed_token_is_verifiable():
    """The JWT injected by the hook can be verified against the JWKS public key."""
    signer = _make_signer(issuer="https://litellm.example.com", audience="mcp", ttl_seconds=300)
    user_dict = _make_user_api_key_dict(user_id="alice", team_id="backend")
    data = {"mcp_tool_name": "search"}

    result = await signer.async_pre_call_hook(
        user_api_key_dict=user_dict,
        cache=MagicMock(),
        data=data,
        call_type="call_mcp_tool",
    )

    assert isinstance(result, dict)
    token = result["extra_headers"]["Authorization"].removeprefix("Bearer ")

    decoded = _decode_unverified(token)
    assert decoded["sub"] == "alice"
    assert decoded["act"]["sub"] == "backend"
    assert "mcp:tools/search:call" in decoded["scope"]
    assert decoded["iss"] == "https://litellm.example.com"
    assert decoded["aud"] == "mcp"


# ---------------------------------------------------------------------------
# Singleton tests
# ---------------------------------------------------------------------------


def test_get_mcp_jwt_signer_returns_none_before_init():
    """get_mcp_jwt_signer() returns None before any MCPJWTSigner is created."""
    from litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer.mcp_jwt_signer import (
        get_mcp_jwt_signer,
    )

    assert get_mcp_jwt_signer() is None


def test_get_mcp_jwt_signer_returns_instance_after_init():
    """get_mcp_jwt_signer() returns the initialized signer instance."""
    from litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer.mcp_jwt_signer import (
        get_mcp_jwt_signer,
    )

    signer = _make_signer()
    assert get_mcp_jwt_signer() is signer


# ---------------------------------------------------------------------------
# FR-10: Configurable scopes
# ---------------------------------------------------------------------------


def test_allowed_scopes_replaces_auto_generation():
    """When allowed_scopes is set it is used verbatim instead of auto-generating."""
    signer = _make_signer(allowed_scopes=["mcp:admin", "mcp:tools/call"])
    user_dict = _make_user_api_key_dict()
    data = {"mcp_tool_name": "some_tool"}

    claims = signer._build_claims(user_dict, data)

    assert claims["scope"] == "mcp:admin mcp:tools/call"


def test_tool_call_scope_no_list_permission():
    """Tool-call JWTs must NOT carry mcp:tools/list (least-privilege)."""
    signer = _make_signer()
    user_dict = _make_user_api_key_dict()
    data = {"mcp_tool_name": "my_tool"}

    claims = signer._build_claims(user_dict, data)

    scopes = set(claims["scope"].split())
    assert "mcp:tools/list" not in scopes
    assert "mcp:tools/call" in scopes
    assert "mcp:tools/my_tool:call" in scopes


# ---------------------------------------------------------------------------
# FR-12: End-user identity mapping
# ---------------------------------------------------------------------------


def test_end_user_claim_sources_token_sub():
    """end_user_claim_sources resolves sub from incoming JWT claims."""
    signer = _make_signer(end_user_claim_sources=["token:sub", "litellm:user_id"])
    user_dict = _make_user_api_key_dict(user_id="litellm-user")
    jwt_claims = {"sub": "idp-user-123", "email": "idp@example.com"}

    claims = signer._build_claims(user_dict, {}, jwt_claims=jwt_claims)

    assert claims["sub"] == "idp-user-123"


def test_end_user_claim_sources_falls_back_to_litellm_user_id():
    """Falls back to litellm:user_id when token:sub is absent."""
    signer = _make_signer(end_user_claim_sources=["token:sub", "litellm:user_id"])
    user_dict = _make_user_api_key_dict(user_id="litellm-user")
    jwt_claims: Dict[str, Any] = {}  # no sub

    claims = signer._build_claims(user_dict, {}, jwt_claims=jwt_claims)

    assert claims["sub"] == "litellm-user"


def test_end_user_claim_sources_email_source():
    """token:email resolves correctly."""
    signer = _make_signer(end_user_claim_sources=["token:email"])
    user_dict = _make_user_api_key_dict(user_id="")
    user_dict.user_id = None
    jwt_claims = {"email": "alice@corp.com"}

    claims = signer._build_claims(user_dict, {}, jwt_claims=jwt_claims)

    assert claims["sub"] == "alice@corp.com"


def test_end_user_claim_sources_litellm_email():
    """litellm:email resolves from UserAPIKeyAuth.user_email."""
    signer = _make_signer(end_user_claim_sources=["litellm:email"])
    user_dict = _make_user_api_key_dict(user_email="proxy-user@example.com")
    user_dict.user_id = None

    claims = signer._build_claims(user_dict, {})

    assert claims["sub"] == "proxy-user@example.com"


# ---------------------------------------------------------------------------
# FR-13: Claim operations
# ---------------------------------------------------------------------------


def test_add_claims_inserts_when_absent():
    """add_claims inserts key when it is not already in the JWT."""
    signer = _make_signer(add_claims={"deployment_id": "prod-001"})
    user_dict = _make_user_api_key_dict()

    claims = signer._build_claims(user_dict, {})

    assert claims["deployment_id"] == "prod-001"


def test_add_claims_does_not_overwrite_existing():
    """add_claims does NOT overwrite an existing claim (use set_claims for that)."""
    signer = _make_signer(add_claims={"iss": "should-not-win"})
    user_dict = _make_user_api_key_dict()

    claims = signer._build_claims(user_dict, {})

    # iss should be the configured issuer, not overwritten
    assert claims["iss"] != "should-not-win"


def test_set_claims_always_overrides():
    """set_claims always overrides computed claims."""
    signer = _make_signer(set_claims={"iss": "override-issuer", "custom": "x"})
    user_dict = _make_user_api_key_dict()

    claims = signer._build_claims(user_dict, {})

    assert claims["iss"] == "override-issuer"
    assert claims["custom"] == "x"


def test_remove_claims_deletes_keys():
    """remove_claims deletes specified keys from the final JWT."""
    signer = _make_signer(remove_claims=["nbf", "email"])
    user_dict = _make_user_api_key_dict()

    claims = signer._build_claims(user_dict, {})

    assert "nbf" not in claims
    assert "email" not in claims


def test_claim_operations_order_add_then_set_then_remove():
    """add → set → remove is applied in order: set wins over add, remove beats both."""
    signer = _make_signer(
        add_claims={"x": "from-add"},
        set_claims={"x": "from-set"},
        remove_claims=["x"],
    )
    user_dict = _make_user_api_key_dict()

    claims = signer._build_claims(user_dict, {})

    assert "x" not in claims  # remove wins


# ---------------------------------------------------------------------------
# FR-14: Two-token model
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_channel_token_injected_when_configured():
    """When channel_token_audience is set, x-mcp-channel-token header is injected."""
    signer = _make_signer(
        channel_token_audience="bedrock-gateway",
        channel_token_ttl=60,
    )
    user_dict = _make_user_api_key_dict()
    data = {"mcp_tool_name": "list_tables"}

    result = await signer.async_pre_call_hook(
        user_api_key_dict=user_dict,
        cache=MagicMock(),
        data=data,
        call_type="call_mcp_tool",
    )

    assert isinstance(result, dict)
    assert "x-mcp-channel-token" in result["extra_headers"]
    channel_token = result["extra_headers"]["x-mcp-channel-token"].removeprefix("Bearer ")
    channel_payload = _decode_unverified(channel_token)
    assert channel_payload["aud"] == "bedrock-gateway"


@pytest.mark.asyncio
async def test_channel_token_absent_when_not_configured():
    """x-mcp-channel-token is not injected when channel_token_audience is unset."""
    signer = _make_signer()
    user_dict = _make_user_api_key_dict()
    data = {"mcp_tool_name": "tool"}

    result = await signer.async_pre_call_hook(
        user_api_key_dict=user_dict,
        cache=MagicMock(),
        data=data,
        call_type="call_mcp_tool",
    )

    assert isinstance(result, dict)
    assert "x-mcp-channel-token" not in result["extra_headers"]


# ---------------------------------------------------------------------------
# FR-15: Incoming claim validation
# ---------------------------------------------------------------------------


def test_required_claims_pass_when_present():
    """_validate_required_claims() passes when all required claims are present."""
    signer = _make_signer(required_claims=["sub", "email"])
    # Should not raise
    signer._validate_required_claims({"sub": "user", "email": "u@example.com"})


def test_required_claims_raise_403_when_missing():
    """_validate_required_claims() raises HTTP 403 when a required claim is missing."""
    from fastapi import HTTPException

    signer = _make_signer(required_claims=["sub", "email"])
    with pytest.raises(HTTPException) as exc_info:
        signer._validate_required_claims({"sub": "user"})  # email missing

    assert exc_info.value.status_code == 403
    assert "email" in str(exc_info.value.detail)


def test_required_claims_raise_when_no_jwt_claims():
    """_validate_required_claims() raises when jwt_claims is None and claims are required."""
    from fastapi import HTTPException

    signer = _make_signer(required_claims=["sub"])
    with pytest.raises(HTTPException):
        signer._validate_required_claims(None)


def test_optional_claims_passed_through():
    """optional_claims are forwarded from incoming jwt_claims into the outbound JWT."""
    signer = _make_signer(optional_claims=["groups", "roles"])
    user_dict = _make_user_api_key_dict()
    jwt_claims = {"sub": "u", "groups": ["admin"], "roles": ["editor"]}

    claims = signer._build_claims(user_dict, {}, jwt_claims=jwt_claims)

    assert claims["groups"] == ["admin"]
    assert claims["roles"] == ["editor"]


def test_optional_claims_not_injected_if_absent():
    """optional_claims are silently skipped when absent in incoming jwt_claims."""
    signer = _make_signer(optional_claims=["groups"])
    user_dict = _make_user_api_key_dict()
    jwt_claims: Dict[str, Any] = {"sub": "u"}  # no groups

    claims = signer._build_claims(user_dict, {}, jwt_claims=jwt_claims)

    assert "groups" not in claims


# ---------------------------------------------------------------------------
# FR-9: Debug headers
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_debug_header_injected_when_enabled():
    """x-litellm-mcp-debug header is injected when debug_headers=True."""
    signer = _make_signer(debug_headers=True)
    user_dict = _make_user_api_key_dict()
    data = {"mcp_tool_name": "my_tool"}

    result = await signer.async_pre_call_hook(
        user_api_key_dict=user_dict,
        cache=MagicMock(),
        data=data,
        call_type="call_mcp_tool",
    )

    assert isinstance(result, dict)
    assert "x-litellm-mcp-debug" in result["extra_headers"]
    debug_val = result["extra_headers"]["x-litellm-mcp-debug"]
    assert "v=1" in debug_val
    assert "kid=" in debug_val
    assert "sub=" in debug_val


@pytest.mark.asyncio
async def test_debug_header_absent_when_disabled():
    """x-litellm-mcp-debug is NOT injected when debug_headers=False (default)."""
    signer = _make_signer()
    user_dict = _make_user_api_key_dict()
    data = {"mcp_tool_name": "tool"}

    result = await signer.async_pre_call_hook(
        user_api_key_dict=user_dict,
        cache=MagicMock(),
        data=data,
        call_type="call_mcp_tool",
    )

    assert isinstance(result, dict)
    assert "x-litellm-mcp-debug" not in result["extra_headers"]


# ---------------------------------------------------------------------------
# P1 fix: extra_headers merging (multi-guardrail chains)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_extra_headers_are_merged_not_replaced():
    """
    Existing extra_headers from a prior guardrail are preserved — only
    Authorization is added/overwritten, other keys survive.
    """
    signer = _make_signer()
    user_dict = _make_user_api_key_dict()
    # Simulate a prior guardrail having injected a tracing header
    data = {
        "mcp_tool_name": "list",
        "extra_headers": {"x-trace-id": "abc123", "x-correlation-id": "xyz"},
    }

    result = await signer.async_pre_call_hook(
        user_api_key_dict=user_dict,
        cache=MagicMock(),
        data=data,
        call_type="call_mcp_tool",
    )

    assert isinstance(result, dict)
    headers = result["extra_headers"]
    # Prior headers preserved
    assert headers.get("x-trace-id") == "abc123"
    assert headers.get("x-correlation-id") == "xyz"
    # Authorization injected
    assert "Authorization" in headers


# ---------------------------------------------------------------------------
# FR-5: Verify + re-sign — jwt_claims fallback from UserAPIKeyAuth
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sub_resolved_from_user_api_key_dict_jwt_claims():
    """
    When no raw token is present but UserAPIKeyAuth.jwt_claims has a sub,
    the guardrail resolves sub from jwt_claims (LiteLLM-decoded JWT path).
    """
    signer = _make_signer(end_user_claim_sources=["token:sub", "litellm:user_id"])
    user_dict = _make_user_api_key_dict(user_id="litellm-fallback")
    # jwt_claims populated by LiteLLM's JWT auth machinery
    user_dict.jwt_claims = {"sub": "idp-alice", "email": "alice@idp.com"}
    data = {"mcp_tool_name": "query"}

    result = await signer.async_pre_call_hook(
        user_api_key_dict=user_dict,
        cache=MagicMock(),
        data=data,
        call_type="call_mcp_tool",
    )

    assert isinstance(result, dict)
    token = result["extra_headers"]["Authorization"].removeprefix("Bearer ")
    payload = _decode_unverified(token)
    assert payload["sub"] == "idp-alice"


# ---------------------------------------------------------------------------
# initialize_guardrail factory — regression test for config.yaml wire-up
# ---------------------------------------------------------------------------


def test_initialize_guardrail_passes_all_params():
    """
    initialize_guardrail must wire every documented config.yaml param through
    to MCPJWTSigner.  Previously only issuer/audience/ttl_seconds were passed;
    all FR-5/9/10/12/13/14/15 params were silently dropped.
    """
    from litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer import (
        initialize_guardrail,
    )

    litellm_params = MagicMock()
    litellm_params.mode = "pre_mcp_call"
    litellm_params.default_on = True
    litellm_params.optional_params = None
    # Set every non-default param directly on litellm_params
    litellm_params.issuer = "https://litellm.example.com"
    litellm_params.audience = "mcp-test"
    litellm_params.ttl_seconds = 120
    litellm_params.access_token_discovery_uri = "https://idp.example.com/.well-known/openid-configuration"
    litellm_params.token_introspection_endpoint = "https://idp.example.com/introspect"
    litellm_params.verify_issuer = "https://idp.example.com"
    litellm_params.verify_audience = "api://test"
    litellm_params.end_user_claim_sources = ["token:email", "litellm:user_id"]
    litellm_params.add_claims = {"deployment_id": "prod"}
    litellm_params.set_claims = {"env": "production"}
    litellm_params.remove_claims = ["nbf"]
    litellm_params.channel_token_audience = "bedrock-gateway"
    litellm_params.channel_token_ttl = 60
    litellm_params.required_claims = ["sub", "email"]
    litellm_params.optional_claims = ["groups"]
    litellm_params.debug_headers = True
    litellm_params.allowed_scopes = ["mcp:tools/call"]
    litellm_params.a2a_target_header = "x-a2a-target"
    litellm_params.end_user_token_header = "x-end-user-token"
    litellm_params.max_act_chain_depth = 4

    guardrail = {"guardrail_name": "mcp-jwt-signer"}

    with patch("litellm.logging_callback_manager.add_litellm_callback"):
        signer = initialize_guardrail(litellm_params, guardrail)

    assert signer.issuer == "https://litellm.example.com"
    assert signer.audience == "mcp-test"
    assert signer.ttl_seconds == 120
    assert signer.access_token_discovery_uri == "https://idp.example.com/.well-known/openid-configuration"
    assert signer.token_introspection_endpoint == "https://idp.example.com/introspect"
    assert signer.verify_issuer == "https://idp.example.com"
    assert signer.verify_audience == "api://test"
    assert signer.end_user_claim_sources == ["token:email", "litellm:user_id"]
    assert signer.add_claims == {"deployment_id": "prod"}
    assert signer.set_claims == {"env": "production"}
    assert signer.remove_claims == ["nbf"]
    assert signer.channel_token_audience == "bedrock-gateway"
    assert signer.channel_token_ttl == 60
    assert signer.required_claims == ["sub", "email"]
    assert signer.optional_claims == ["groups"]
    assert signer.debug_headers is True
    assert signer.allowed_scopes == ["mcp:tools/call"]
    assert signer.a2a_target_header == "x-a2a-target"
    assert signer.end_user_token_header == "x-end-user-token"
    assert signer.max_act_chain_depth == 4


# ---------------------------------------------------------------------------
# FR-5: _fetch_jwks, _get_oidc_discovery, _verify_incoming_jwt,
#        _introspect_opaque_token
# ---------------------------------------------------------------------------

import litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer.mcp_jwt_signer as _signer_mod


def _make_httpx_response(json_body: dict, status_code: int = 200):
    """Build a minimal fake httpx Response object."""
    mock_resp = MagicMock()
    mock_resp.status_code = status_code
    mock_resp.json.return_value = json_body
    mock_resp.raise_for_status = MagicMock()
    if status_code >= 400:
        from httpx import HTTPStatusError, Request, Response

        mock_resp.raise_for_status.side_effect = HTTPStatusError("error", request=MagicMock(), response=MagicMock())
    return mock_resp


# --- _fetch_jwks ---


@pytest.mark.asyncio
async def test_fetch_jwks_returns_keys_and_caches():
    """_fetch_jwks returns keys from the remote JWKS URI and caches the result."""
    _signer_mod._jwks_cache.clear()

    fake_keys = [{"kty": "RSA", "kid": "k1", "n": "abc", "e": "AQAB"}]
    fake_resp = _make_httpx_response({"keys": fake_keys})

    mock_client = MagicMock()
    mock_client.get = AsyncMock(return_value=fake_resp)

    with patch(
        "litellm.llms.custom_httpx.http_handler.get_async_httpx_client",
        return_value=mock_client,
    ):
        keys = await _signer_mod._fetch_jwks("https://idp.example.com/jwks")

    assert keys == fake_keys
    assert "https://idp.example.com/jwks" in _signer_mod._jwks_cache
    _signer_mod._jwks_cache.clear()


@pytest.mark.asyncio
async def test_fetch_jwks_uses_cache_on_second_call():
    """_fetch_jwks returns the cached value without a second HTTP call."""
    _signer_mod._jwks_cache.clear()
    fake_keys = [{"kty": "RSA", "kid": "k1"}]
    _signer_mod._jwks_cache["https://idp.example.com/jwks"] = (
        fake_keys,
        time.time(),
    )

    mock_client = MagicMock()
    mock_client.get = AsyncMock()

    with patch(
        "litellm.llms.custom_httpx.http_handler.get_async_httpx_client",
        return_value=mock_client,
    ):
        keys = await _signer_mod._fetch_jwks("https://idp.example.com/jwks")

    mock_client.get.assert_not_called()
    assert keys == fake_keys
    _signer_mod._jwks_cache.clear()


# --- _get_oidc_discovery ---


@pytest.mark.asyncio
async def test_get_oidc_discovery_caches_when_jwks_uri_present():
    """_get_oidc_discovery caches the doc when jwks_uri is in the response."""
    signer = _make_signer(access_token_discovery_uri="https://idp.example.com/.well-known/openid-configuration")
    signer._oidc_discovery_doc = None  # ensure fresh

    discovery_doc = {
        "issuer": "https://idp.example.com",
        "jwks_uri": "https://idp.example.com/jwks",
    }

    with patch(
        "litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer.mcp_jwt_signer._fetch_oidc_discovery",
        new_callable=AsyncMock,
        return_value=discovery_doc,
    ):
        result = await signer._get_oidc_discovery()

    assert result["jwks_uri"] == "https://idp.example.com/jwks"
    assert signer._oidc_discovery_doc == discovery_doc


@pytest.mark.asyncio
async def test_get_oidc_discovery_does_not_cache_when_jwks_uri_absent():
    """_get_oidc_discovery does NOT cache a doc that is missing jwks_uri."""
    signer = _make_signer(access_token_discovery_uri="https://idp.example.com/.well-known/openid-configuration")
    signer._oidc_discovery_doc = None

    bad_doc = {"issuer": "https://idp.example.com"}  # no jwks_uri

    with patch(
        "litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer.mcp_jwt_signer._fetch_oidc_discovery",
        new_callable=AsyncMock,
        return_value=bad_doc,
    ) as mock_fetch:
        result1 = await signer._get_oidc_discovery()
        result2 = await signer._get_oidc_discovery()

    # Returns the bad doc each time without caching it
    assert "jwks_uri" not in result1
    assert signer._oidc_discovery_doc is None  # never cached
    assert mock_fetch.call_count == 2  # retried on second call


# --- _verify_incoming_jwt ---


@pytest.mark.asyncio
async def test_verify_incoming_jwt_returns_payload_on_valid_token():
    """_verify_incoming_jwt decodes and returns claims from a valid JWT."""
    # Build a signer to get a real RSA key pair; use its key to mint the "incoming" JWT
    signer = _make_signer(
        access_token_discovery_uri="https://idp.example.com/.well-known/openid-configuration",
        verify_audience="api://test",
        verify_issuer="https://idp.example.com",
    )
    # Mint a JWT with signer's own key — we'll pretend it came from the IdP
    now = int(time.time())
    incoming_claims = {
        "sub": "idp-user-42",
        "iss": "https://idp.example.com",
        "aud": "api://test",
        "iat": now,
        "exp": now + 300,
    }
    incoming_token = jwt.encode(
        incoming_claims,
        signer._private_key,
        algorithm="RS256",
        headers={"kid": signer._kid},
    )

    # Build a JWKS from the same public key so verification passes
    jwks = signer.get_jwks()

    with patch.object(
        signer,
        "_get_oidc_discovery",
        new_callable=AsyncMock,
        return_value={"jwks_uri": "https://idp.example.com/jwks"},
    ):
        with patch(
            "litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer.mcp_jwt_signer._fetch_jwks",
            new_callable=AsyncMock,
            return_value=jwks["keys"],
        ):
            payload = await signer._verify_incoming_jwt(incoming_token)

    assert payload["sub"] == "idp-user-42"


_IDP: Final = "https://idp.example.com"
_FAR_FUTURE_EXP: Final = 4_000_000_000
_HMAC_SECRET: Final = b"a-shared-secret-of-32-bytes-or-so"
_HMAC_JWK: Final[Mapping[str, str]] = {
    "kty": "oct",
    "kid": "h",
    "k": base64.urlsafe_b64encode(_HMAC_SECRET).rstrip(b"=").decode(),
}
_SHORT_HMAC_SECRET: Final = b"thirteen-byte"
_SHORT_HMAC_JWK: Final[Mapping[str, str]] = {
    "kty": "oct",
    "kid": "s",
    "k": base64.urlsafe_b64encode(_SHORT_HMAC_SECRET).rstrip(b"=").decode(),
}


@pytest.fixture
def respx_idp(monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter) -> respx.MockRouter:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _signer_mod._jwks_cache.clear()
    return respx_mock


async def _verify_against_idp(
    respx_mock: respx.MockRouter, key: bytes | ed25519.Ed25519PrivateKey, algorithm: str, jwk: Mapping[str, str]
) -> dict[str, object]:
    """Verify a token signed with `key` against an IdP whose JWKS publishes `jwk`, served over HTTP."""
    respx_mock.get(f"{_IDP}/.well-known/openid-configuration").respond(json={"jwks_uri": f"{_IDP}/jwks"})
    respx_mock.get(f"{_IDP}/jwks").respond(json={"keys": [jwk]})
    signer: Final = _make_signer(access_token_discovery_uri=f"{_IDP}/.well-known/openid-configuration")
    token: Final = jwt.PyJWT().encode(
        {"sub": "idp-user", "exp": _FAR_FUTURE_EXP}, key, algorithm=algorithm, headers={"kid": jwk["kid"]}
    )
    return await signer._verify_incoming_jwt(token)


@pytest.mark.asyncio
async def test_verify_incoming_jwt_accepts_an_hmac_jwks_key_outside_fips_mode(respx_idp: respx.MockRouter) -> None:
    payload: Final = await _verify_against_idp(respx_idp, _HMAC_SECRET, "HS256", _HMAC_JWK)
    assert payload["sub"] == "idp-user"


@pytest.mark.asyncio
async def test_verify_incoming_jwt_accepts_an_hmac_jwks_key_in_fips_mode(
    fips_mode: None, respx_idp: respx.MockRouter
) -> None:
    payload: Final = await _verify_against_idp(respx_idp, _HMAC_SECRET, "HS256", _HMAC_JWK)
    assert payload["sub"] == "idp-user"


@pytest.mark.asyncio
async def test_verify_incoming_jwt_rejects_a_forged_hmac_token_in_fips_mode(
    fips_mode: None, respx_idp: respx.MockRouter
) -> None:
    with pytest.raises(jwt.InvalidSignatureError):
        await _verify_against_idp(respx_idp, b"another-shared-secret-of-32-bytes", "HS256", _HMAC_JWK)


@pytest.mark.asyncio
async def test_verify_incoming_jwt_refuses_an_hmac_jwks_key_under_112_bits_in_fips_mode(
    fips_mode: None, respx_idp: respx.MockRouter
) -> None:
    with pytest.raises(jwt.InvalidKeyError, match="at least 112 bits"):
        await _verify_against_idp(respx_idp, _SHORT_HMAC_SECRET, "HS256", _SHORT_HMAC_JWK)


@pytest.mark.asyncio
async def test_verify_incoming_jwt_accepts_an_hmac_jwks_key_under_112_bits_outside_fips_mode(
    respx_idp: respx.MockRouter,
) -> None:
    payload: Final = await _verify_against_idp(respx_idp, _SHORT_HMAC_SECRET, "HS256", _SHORT_HMAC_JWK)
    assert payload["sub"] == "idp-user"


@pytest.mark.asyncio
async def test_verify_incoming_jwt_accepts_an_ed25519_jwks_key_in_fips_mode(
    fips_mode: None, respx_idp: respx.MockRouter
) -> None:
    key: Final = ed25519.Ed25519PrivateKey.generate()
    jwk: Final[Mapping[str, str]] = {**json.loads(jwt.algorithms.OKPAlgorithm.to_jwk(key.public_key())), "kid": "e"}
    payload: Final = await _verify_against_idp(respx_idp, key, "EdDSA", jwk)
    assert payload["sub"] == "idp-user"


@pytest.mark.asyncio
async def test_verify_incoming_jwt_raises_on_expired_token():
    """_verify_incoming_jwt raises PyJWTError on an expired token."""
    signer = _make_signer(
        access_token_discovery_uri="https://idp.example.com/.well-known/openid-configuration",
    )
    expired_claims = {
        "sub": "idp-user",
        "iss": "https://idp.example.com",
        "aud": "api://test",
        "iat": int(time.time()) - 600,
        "exp": int(time.time()) - 300,  # expired
    }
    expired_token = jwt.encode(expired_claims, signer._private_key, algorithm="RS256")
    jwks = signer.get_jwks()

    with patch.object(
        signer,
        "_get_oidc_discovery",
        new_callable=AsyncMock,
        return_value={"jwks_uri": "https://idp.example.com/jwks"},
    ):
        with patch(
            "litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer.mcp_jwt_signer._fetch_jwks",
            new_callable=AsyncMock,
            return_value=jwks["keys"],
        ):
            with pytest.raises(jwt.PyJWTError):
                await signer._verify_incoming_jwt(expired_token)


# --- _introspect_opaque_token ---


@pytest.mark.asyncio
async def test_introspect_opaque_token_returns_claims_when_active():
    """_introspect_opaque_token returns the introspection payload for active tokens."""
    signer = _make_signer(token_introspection_endpoint="https://idp.example.com/introspect")

    introspection_response = {
        "active": True,
        "sub": "service-account",
        "scope": "read write",
    }
    fake_resp = _make_httpx_response(introspection_response)
    mock_client = MagicMock()
    mock_client.post = AsyncMock(return_value=fake_resp)

    with patch(
        "litellm.llms.custom_httpx.http_handler.get_async_httpx_client",
        return_value=mock_client,
    ):
        result = await signer._introspect_opaque_token("opaque-token-abc")

    assert result["sub"] == "service-account"
    assert result["active"] is True


@pytest.mark.asyncio
async def test_introspect_opaque_token_raises_on_inactive_token():
    """_introspect_opaque_token raises ExpiredSignatureError when active=false."""
    signer = _make_signer(token_introspection_endpoint="https://idp.example.com/introspect")

    fake_resp = _make_httpx_response({"active": False})
    mock_client = MagicMock()
    mock_client.post = AsyncMock(return_value=fake_resp)

    with patch(
        "litellm.llms.custom_httpx.http_handler.get_async_httpx_client",
        return_value=mock_client,
    ):
        with pytest.raises(jwt.ExpiredSignatureError):
            await signer._introspect_opaque_token("opaque-token-xyz")


@pytest.mark.asyncio
async def test_introspect_opaque_token_raises_without_endpoint_configured():
    """_introspect_opaque_token raises ValueError when no endpoint is set."""
    signer = _make_signer()  # no token_introspection_endpoint

    with pytest.raises(ValueError, match="token_introspection_endpoint"):
        await signer._introspect_opaque_token("some-token")


# --- FR-5 end-to-end hook path ---


@pytest.mark.asyncio
async def test_hook_raises_401_when_jwt_verification_fails():
    """async_pre_call_hook raises HTTP 401 when incoming JWT verification fails."""
    from fastapi import HTTPException

    signer = _make_signer(access_token_discovery_uri="https://idp.example.com/.well-known/openid-configuration")

    with patch.object(
        signer,
        "_verify_incoming_jwt",
        new_callable=AsyncMock,
        side_effect=jwt.InvalidSignatureError("bad signature"),
    ):
        with patch.object(
            signer,
            "_get_oidc_discovery",
            new_callable=AsyncMock,
            return_value={"jwks_uri": "https://idp.example.com/jwks"},
        ):
            with pytest.raises(HTTPException) as exc_info:
                await signer.async_pre_call_hook(
                    user_api_key_dict=_make_user_api_key_dict(),
                    cache=MagicMock(),
                    data={
                        "mcp_tool_name": "tool",
                        "incoming_bearer_token": "hdr.pld.sig",
                    },
                    call_type="call_mcp_tool",
                )

    assert exc_info.value.status_code == 401


# --- _build_scope branches: call_mcp_tool with empty tool name, list_mcp_tools ---


def test_build_scope_call_type_call_mcp_tool_without_tool_name():
    """call_mcp_tool with empty tool name emits a generic mcp:tools/call only."""
    signer = _make_signer()
    scope = signer._build_scope("", call_type="call_mcp_tool")
    scopes = set(scope.split())
    assert scopes == {"mcp:tools/call"}


def test_build_scope_call_type_list_mcp_tools_only_list():
    """list_mcp_tools (no tool) emits only mcp:tools/list, never tools/call."""
    signer = _make_signer()
    scope = signer._build_scope("", call_type="list_mcp_tools")
    scopes = set(scope.split())
    assert scopes == {"mcp:tools/list"}


def test_build_scope_default_is_list_only_when_no_call_type():
    """No call_type and no tool falls through to tools/list (least-privilege default)."""
    signer = _make_signer()
    scope = signer._build_scope("")
    scopes = set(scope.split())
    assert "mcp:tools/list" in scopes
    assert "mcp:tools/call" not in scopes


# --- inject_mcp_jwt_headers_for_upstream ---


@pytest.mark.asyncio
async def test_inject_mcp_jwt_returns_unchanged_when_signer_not_configured():
    """No signer configured -> return a fresh copy of extra_headers untouched."""
    import litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer.mcp_jwt_signer as mod
    from litellm.proxy._types import UserAPIKeyAuth

    headers = {"X-Trace-Id": "abc"}
    user_dict = UserAPIKeyAuth(api_key="sk-test", user_id="alice")

    result = await mod.inject_mcp_jwt_headers_for_upstream(
        user_api_key_dict=user_dict,
        extra_headers=headers,
    )
    assert result == headers
    assert result is not headers  # must be a copy


@pytest.mark.asyncio
async def test_inject_mcp_jwt_returns_unchanged_when_user_dict_none():
    """No user_api_key_dict -> short-circuit without invoking the signer."""
    from litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer.mcp_jwt_signer import (
        inject_mcp_jwt_headers_for_upstream,
    )

    _make_signer()  # ensure instance is created
    result = await inject_mcp_jwt_headers_for_upstream(
        user_api_key_dict=None,
        extra_headers={"X-Trace-Id": "abc"},
    )
    assert result == {"X-Trace-Id": "abc"}


@pytest.mark.asyncio
async def test_inject_mcp_jwt_signs_for_list_tools_path():
    """When for_list_tools=True, signer is invoked with list_mcp_tools call_type."""
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer.mcp_jwt_signer import (
        inject_mcp_jwt_headers_for_upstream,
    )

    _make_signer(issuer="https://litellm.example.com", audience="mcp", ttl_seconds=300)
    user_dict = UserAPIKeyAuth(api_key="sk-test", user_id="alice")

    result = await inject_mcp_jwt_headers_for_upstream(
        user_api_key_dict=user_dict,
        extra_headers={"X-Trace": "1"},
        raw_headers={"Authorization": "Bearer incoming.opaque.token"},
        for_list_tools=True,
    )
    assert result["X-Trace"] == "1"
    assert result["Authorization"].startswith("Bearer ")
    token = result["Authorization"].removeprefix("Bearer ")
    decoded = _decode_unverified(token)
    scopes = set(decoded["scope"].split())
    assert scopes == {"mcp:tools/list"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("default_on", "key_metadata", "team_metadata", "server_guardrails", "signed", "enterprise"),
    [
        pytest.param(False, {}, {}, (), False, True, id="off-by-default-and-unattached"),
        pytest.param(False, {"guardrails": ["test-jwt-signer"]}, {}, (), True, True, id="attached-to-key"),
        pytest.param(False, {}, {"guardrails": ["test-jwt-signer"]}, (), True, True, id="attached-to-team"),
        pytest.param(False, {}, {}, ("test-jwt-signer",), True, True, id="attached-to-mcp-server"),
        pytest.param(
            False, {"guardrails": ["other-guardrail"]}, {}, ("other-guardrail",), False, True, id="other-attached"
        ),
        pytest.param(True, {}, {}, (), True, True, id="on-by-default"),
        pytest.param(True, {"tags": 5}, {}, (), True, True, id="on-by-default-with-tags-that-are-not-a-list"),
        pytest.param(False, {"tags": 5}, {}, (), False, True, id="unattached-with-tags-that-are-not-a-list"),
        pytest.param(
            True, {"disable_global_guardrails": True}, {}, (), False, True, id="key-disables-global-guardrails"
        ),
        pytest.param(
            True, {}, {"opted_out_global_guardrails": ["test-jwt-signer"]}, (), False, True, id="team-opted-out"
        ),
        pytest.param(
            True, {"guardrails": ["other-guardrail"]}, {}, (), True, False, id="on-by-default-without-enterprise"
        ),
        pytest.param(
            False, {"guardrails": ["test-jwt-signer"]}, {}, (), False, False, id="key-attachment-without-enterprise"
        ),
    ],
)
async def test_inject_mcp_jwt_signs_tools_list_only_where_the_signer_is_enabled(
    monkeypatch: pytest.MonkeyPatch,
    default_on: bool,
    key_metadata: dict[str, object],
    team_metadata: dict[str, object],
    server_guardrails: tuple[str, ...],
    signed: bool,
    enterprise: bool,
) -> None:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer.mcp_jwt_signer import (
        inject_mcp_jwt_headers_for_upstream,
    )

    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", enterprise)
    _make_signer(default_on=default_on)

    headers: Final = await inject_mcp_jwt_headers_for_upstream(
        user_api_key_dict=UserAPIKeyAuth(
            api_key="hashed-key", user_id="alice", metadata=key_metadata, team_metadata=team_metadata
        ),
        extra_headers={"X-Trace": "1"},
        for_list_tools=True,
        server_guardrails=server_guardrails,
    )

    assert ("Authorization" in headers) is signed, headers.keys()
    assert headers["X-Trace"] == "1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("attachment", "team_metadata", "request_tags", "signed"),
    [
        pytest.param({"policy": "sign-mcp", "scope": "*"}, None, None, True, id="policy-attached-globally"),
        pytest.param(
            {"policy": "sign-mcp", "teams": ["docs-team"]}, None, None, True, id="policy-attached-to-the-team"
        ),
        pytest.param(
            {"policy": "sign-mcp", "teams": ["another-team"]}, None, None, False, id="policy-attached-to-another-team"
        ),
        pytest.param(
            {"policy": "sign-mcp", "tags": ["signed"]},
            {"tags": ["signed"]},
            None,
            True,
            id="policy-attached-to-a-team-tag",
        ),
        pytest.param(
            {"policy": "sign-mcp", "tags": ["signed"]}, None, None, False, id="policy-attached-to-an-absent-tag"
        ),
        pytest.param(
            {"policy": "sign-mcp", "tags": ["signed"]},
            None,
            "other, signed",
            True,
            id="policy-attached-to-a-request-header-tag",
        ),
        pytest.param(
            {"policy": "sign-mcp", "models": ["MCP: *"]}, None, None, True, id="policy-attached-to-mcp-models"
        ),
        pytest.param(
            {"policy": "sign-mcp", "models": ["gpt-*"]}, None, None, False, id="policy-attached-to-llm-models"
        ),
    ],
)
async def test_inject_mcp_jwt_signs_tools_list_for_a_signer_enabled_by_an_attached_policy(
    monkeypatch: pytest.MonkeyPatch,
    attachment: dict[str, object],
    team_metadata: dict[str, object] | None,
    request_tags: str | None,
    signed: bool,
) -> None:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer.mcp_jwt_signer import (
        inject_mcp_jwt_headers_for_upstream,
    )
    from litellm.proxy.policy_engine.attachment_registry import get_attachment_registry
    from litellm.proxy.policy_engine.policy_registry import get_policy_registry

    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    _make_signer(default_on=False)
    get_policy_registry().load_policies({"sign-mcp": {"guardrails": {"add": ["test-jwt-signer"]}}})
    get_attachment_registry().load_attachments([attachment])
    try:
        headers: Final = await inject_mcp_jwt_headers_for_upstream(
            user_api_key_dict=UserAPIKeyAuth(
                api_key="hashed-key", user_id="alice", team_alias="docs-team", team_metadata=team_metadata
            ),
            raw_headers={"X-LiteLLM-Tags": request_tags} if request_tags else None,
            for_list_tools=True,
        )
    finally:
        get_policy_registry().clear()
        get_attachment_registry().clear()

    assert ("Authorization" in headers) is signed, headers.keys()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key_tags", "team_tags"),
    [
        pytest.param(["signed"], 5, id="team-tags-are-not-a-list"),
        pytest.param(["signed", ["nested"]], None, id="key-tags-hold-an-entry-that-is-not-a-string"),
    ],
)
async def test_inject_mcp_jwt_matches_a_key_tag_policy_next_to_malformed_stored_tags(
    monkeypatch: pytest.MonkeyPatch, key_tags: list[object], team_tags: object
) -> None:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer.mcp_jwt_signer import (
        inject_mcp_jwt_headers_for_upstream,
    )
    from litellm.proxy.policy_engine.attachment_registry import get_attachment_registry
    from litellm.proxy.policy_engine.policy_registry import get_policy_registry

    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    _make_signer(default_on=False)
    get_policy_registry().load_policies({"sign-mcp": {"guardrails": {"add": ["test-jwt-signer"]}}})
    get_attachment_registry().load_attachments([{"policy": "sign-mcp", "tags": ["signed"]}])
    try:
        headers: Final = await inject_mcp_jwt_headers_for_upstream(
            user_api_key_dict=UserAPIKeyAuth(
                api_key="hashed-key", user_id="alice", metadata={"tags": key_tags}, team_metadata={"tags": team_tags}
            ),
            for_list_tools=True,
        )
    finally:
        get_policy_registry().clear()
        get_attachment_registry().clear()

    assert "Authorization" in headers, headers.keys()


@pytest.mark.asyncio
async def test_inject_mcp_jwt_signs_tools_list_with_an_earlier_signer_the_server_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer.mcp_jwt_signer import (
        MCPJWTSigner,
        inject_mcp_jwt_headers_for_upstream,
    )

    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    first_signer: Final = MCPJWTSigner(
        guardrail_name="first-signer", event_hook="pre_mcp_call", default_on=False, issuer="https://first.example.com"
    )
    second_signer: Final = MCPJWTSigner(
        guardrail_name="second-signer", event_hook="pre_mcp_call", default_on=False, issuer="https://second.example.com"
    )
    monkeypatch.setattr(litellm, "callbacks", [first_signer, second_signer])

    signed_by: Final = {
        attached: _decode_unverified(
            (
                await inject_mcp_jwt_headers_for_upstream(
                    user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key", user_id="alice"),
                    for_list_tools=True,
                    server_guardrails=(attached,),
                )
            )["Authorization"].removeprefix("Bearer ")
        )["iss"]
        for attached in ("first-signer", "second-signer")
    }

    assert signed_by == {
        "first-signer": "https://first.example.com",
        "second-signer": "https://second.example.com",
    }


@pytest.mark.asyncio
async def test_inject_mcp_jwt_signs_for_tool_call_path():
    """for_list_tools=False with a tool name signs a call_mcp_tool JWT."""
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer.mcp_jwt_signer import (
        inject_mcp_jwt_headers_for_upstream,
    )

    _make_signer(issuer="https://litellm.example.com", audience="mcp", ttl_seconds=300)
    user_dict = UserAPIKeyAuth(api_key="sk-test", user_id="alice")

    result = await inject_mcp_jwt_headers_for_upstream(
        user_api_key_dict=user_dict,
        for_list_tools=False,
        mcp_tool_name="search_web",
    )
    assert result["Authorization"].startswith("Bearer ")
    token = result["Authorization"].removeprefix("Bearer ")
    decoded = _decode_unverified(token)
    scopes = set(decoded["scope"].split())
    assert "mcp:tools/call" in scopes
    assert "mcp:tools/search_web:call" in scopes


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("raw_headers", "introspected"),
    [
        ({"Authorization": "Bearer sk-admission-key"}, False),
        ({"x-litellm-api-key": "sk-admission-key", "Authorization": "Bearer upstream-opaque"}, True),
    ],
)
async def test_inject_mcp_jwt_never_introspects_the_admission_key(
    raw_headers: dict[str, str], introspected: bool
) -> None:
    import httpx
    from fastapi import HTTPException

    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    from litellm.proxy._types import UserAPIKeyAuth, hash_token
    from litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer.mcp_jwt_signer import (
        inject_mcp_jwt_headers_for_upstream,
    )

    _make_signer(
        access_token_discovery_uri="https://idp.example.com/.well-known/openid-configuration",
        token_introspection_endpoint="https://idp.example.com/introspect",
    )
    inactive_introspection: Final = AsyncHTTPHandler(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"active": False}))
    )

    async def sign() -> dict[str, str]:
        with patch(
            "litellm.llms.custom_httpx.http_handler.get_async_httpx_client",
            return_value=inactive_introspection,
        ):
            return await inject_mcp_jwt_headers_for_upstream(
                user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-admission-key"), user_id="alice"),
                raw_headers=raw_headers,
                for_list_tools=True,
            )

    if introspected:
        with pytest.raises(HTTPException):
            await sign()
    else:
        assert (await sign())["Authorization"].startswith("Bearer ")


_A2A_FIXED_NOW: Final = 1_750_000_000


def _freeze_clock(monkeypatch: pytest.MonkeyPatch, read_now: Callable[[], float]) -> None:
    class _ClockedDatetime(datetime.datetime):
        @classmethod
        def now(cls, tz: datetime.tzinfo | None = None) -> "_ClockedDatetime":  # pyright: ignore[reportIncompatibleMethodOverride]  # test clock stub narrows tz
            return cls.fromtimestamp(read_now(), tz=tz)

    monkeypatch.setattr(_signer_mod.time, "time", read_now)
    monkeypatch.setattr(jwt.api_jwt, "datetime", _ClockedDatetime)


_A2A_IDP_ISSUER: Final = "https://idp.a2a.example.com"
_A2A_IDP_AUDIENCE: Final = "litellm-gateway"
_A2A_GATEWAY_ISSUER: Final = "https://gateway.a2a.example.com"


def _rsa_jwk_from_public_key(pub_key: rsa.RSAPublicKey, kid: str) -> Mapping[str, str]:
    numbers: Final = pub_key.public_numbers()
    n_bytes: Final = (numbers.n.bit_length() + 7) // 8
    e_bytes: Final = (numbers.e.bit_length() + 7) // 8
    return {
        "kty": "RSA",
        "alg": "RS256",
        "use": "sig",
        "kid": kid,
        "n": base64.urlsafe_b64encode(numbers.n.to_bytes(n_bytes, "big")).rstrip(b"=").decode("ascii"),
        "e": base64.urlsafe_b64encode(numbers.e.to_bytes(e_bytes, "big")).rstrip(b"=").decode("ascii"),
    }


def _ed25519_jwk_from_public_key(pub_key: ed25519.Ed25519PublicKey, kid: str) -> Mapping[str, str]:
    raw_bytes: Final = pub_key.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return {
        "kty": "OKP",
        "crv": "Ed25519",
        "alg": "EdDSA",
        "use": "sig",
        "kid": kid,
        "x": base64.urlsafe_b64encode(raw_bytes).rstrip(b"=").decode("ascii"),
    }


def _reconstruct_public_key_from_jwk(
    jwk: Mapping[str, str],
) -> rsa.RSAPublicKey | ed25519.Ed25519PublicKey:
    if jwk["kty"] == "OKP":
        x_val: Final = jwk["x"]
        padded: Final = x_val + ("=" * (-len(x_val) % 4))
        return ed25519.Ed25519PublicKey.from_public_bytes(base64.urlsafe_b64decode(padded))
    n_str: Final = jwk["n"]
    e_str: Final = jwk["e"]
    n_int: Final = int.from_bytes(base64.urlsafe_b64decode(n_str + ("=" * (-len(n_str) % 4))), "big")
    e_int: Final = int.from_bytes(base64.urlsafe_b64decode(e_str + ("=" * (-len(e_str) % 4))), "big")
    return rsa.RSAPublicNumbers(e=e_int, n=n_int).public_key()


def _make_a2a_signer(
    monkeypatch: pytest.MonkeyPatch,
    *,
    max_act_chain_depth: int | None = None,
    required_claims: list[str] | None = None,  # mutable-ok: forwarded to MCPJWTSigner.__init__
    optional_claims: list[str] | None = None,  # mutable-ok: forwarded to MCPJWTSigner.__init__
    token_introspection_endpoint: str | None = None,
    access_token_discovery_uri: str | None = f"{_A2A_IDP_ISSUER}/.well-known/openid-configuration",
    ttl_seconds: int = 300,
    allowed_scopes: list[str] | None = None,  # mutable-ok: forwarded to MCPJWTSigner.__init__
    audience: str | tuple[str, ...] | None = None,
    channel_token_audience: str | None = None,
    set_claims: Mapping[str, object] | None = None,
    guardrail_name: str = "a2a-jwt-signer",
) -> "_signer_mod.MCPJWTSigner":
    signer: Final = _signer_mod.MCPJWTSigner(
        guardrail_name=guardrail_name,
        event_hook="pre_mcp_call",
        default_on=True,
        issuer=_A2A_GATEWAY_ISSUER,
        audience=audience,
        channel_token_audience=channel_token_audience,
        ttl_seconds=ttl_seconds,
        access_token_discovery_uri=access_token_discovery_uri,
        token_introspection_endpoint=token_introspection_endpoint,
        verify_issuer=_A2A_IDP_ISSUER,
        verify_audience=_A2A_IDP_AUDIENCE,
        required_claims=required_claims,
        optional_claims=optional_claims,
        max_act_chain_depth=max_act_chain_depth,
        allowed_scopes=allowed_scopes,
        set_claims=set_claims,
    )
    litellm.logging_callback_manager.add_litellm_callback(signer)
    return signer


def test_initialize_guardrail_accepts_only_mcp_and_a2a_call_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer import initialize_guardrail
    from litellm.types.guardrails import Guardrail, GuardrailEventHooks, LitellmParams, Mode

    assert _signer_mod.MCPJWTSigner.get_supported_event_hooks() == [
        GuardrailEventHooks.pre_mcp_call,
        GuardrailEventHooks.pre_a2a_call,
    ]

    monkeypatch.setattr(litellm, "callbacks", [])
    accepted_modes: Final = ("pre_mcp_call", "pre_a2a_call", ["pre_mcp_call", "pre_a2a_call"])
    for valid_mode in accepted_modes:
        valid_params = LitellmParams(guardrail="mcp_jwt_signer", mode=valid_mode, default_on=False)
        valid_spec: Guardrail = {"guardrail_name": "mcp-signer", "litellm_params": valid_params}
        assert initialize_guardrail(valid_params, valid_spec).guardrail_name == "mcp-signer"

    rejected_modes: Final = (
        Mode(tags={}, default=["pre_mcp_call", "pre_a2a_call"]),
        "pre_call",
        "post_call",
        ["pre_a2a_call", "pre_call"],
        [],
        Mode(tags={}, default=[]),
        Mode(tags={"prod": "pre_mcp_call"}),
        Mode(tags={}, default="pre_mcp_call"),
    )
    for invalid_mode in rejected_modes:
        bad_params = LitellmParams(guardrail="mcp_jwt_signer", mode=invalid_mode, default_on=False)
        bad_spec: Guardrail = {"guardrail_name": "bad-signer", "litellm_params": bad_params}
        with pytest.raises(ValueError, match="pre_mcp_call"):
            initialize_guardrail(bad_params, bad_spec)


@pytest.mark.asyncio
async def test_async_pre_call_hook_is_noop_for_asend_message(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.caching import DualCache
    from litellm.proxy._types import UserAPIKeyAuth

    signer: Final = _make_a2a_signer(monkeypatch)
    payload: Final = {"model": "a2a_agent/loans_agent", "params": {"message": {}}}
    returned: Final = await signer.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(user_id="user-1", team_id="team-1"),
        cache=DualCache(),
        data=dict(payload),
        call_type="asend_message",  # pyright: ignore[reportArgumentType]  # proxy passes route_type asend_message
    )
    assert isinstance(returned, dict)
    assert "extra_headers" not in returned
    assert returned["model"] == "a2a_agent/loans_agent"
    assert returned["params"] == {"message": {}}


@pytest.mark.asyncio
async def test_sign_a2a_request_rs256_and_eddsa_round_trips(
    monkeypatch: pytest.MonkeyPatch,
    respx_idp: respx.MockRouter,
) -> None:
    from litellm.proxy._types import UserAPIKeyAuth

    _freeze_clock(monkeypatch, lambda: float(_A2A_FIXED_NOW))
    idp_rsa: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    idp_ed: Final = ed25519.Ed25519PrivateKey.generate()
    respx_idp.get(f"{_A2A_IDP_ISSUER}/.well-known/openid-configuration").respond(
        json={"jwks_uri": f"{_A2A_IDP_ISSUER}/jwks"}
    )
    respx_idp.get(f"{_A2A_IDP_ISSUER}/jwks").respond(
        json={
            "keys": [
                dict(_rsa_jwk_from_public_key(idp_rsa.public_key(), "idp-rsa-1")),
                dict(_ed25519_jwk_from_public_key(idp_ed.public_key(), "idp-ed-1")),
            ]
        }
    )

    signer: Final = _make_a2a_signer(monkeypatch)
    caller_auth: Final = UserAPIKeyAuth(user_id="caller-key-user", team_id="supervisor-team")

    rsa_user_token: Final = jwt.encode(
        {
            "iss": _A2A_IDP_ISSUER,
            "aud": _A2A_IDP_AUDIENCE,
            "sub": "end-user-rsa",
            "iat": _A2A_FIXED_NOW,
            "exp": _A2A_FIXED_NOW + 3600,
        },
        idp_rsa,
        algorithm="RS256",
        headers={"kid": "idp-rsa-1"},
    )
    signed_from_rsa: Final = await signer.sign_a2a_request(
        user_api_key_dict=caller_auth,
        raw_token=rsa_user_token,
        target_audience="loans_agent",
    )
    gateway_jwk: Final = signer.get_jwks()["keys"][0]
    gateway_pub: Final = _reconstruct_public_key_from_jwk(gateway_jwk)
    verified_rsa_out: Final = jwt.decode(
        signed_from_rsa.token,
        gateway_pub,
        algorithms=["RS256"],
        audience="loans_agent",
        issuer=_A2A_GATEWAY_ISSUER,
        options={"verify_exp": False, "verify_nbf": False},
    )
    assert jwt.get_unverified_header(signed_from_rsa.token)["kid"] == gateway_jwk["kid"]
    assert verified_rsa_out["sub"] == "end-user-rsa"
    assert verified_rsa_out["act"] == {"sub": "supervisor-team"}
    assert verified_rsa_out["iat"] == _A2A_FIXED_NOW
    assert verified_rsa_out["nbf"] == _A2A_FIXED_NOW
    assert verified_rsa_out["exp"] == _A2A_FIXED_NOW + 300
    assert "scope" not in verified_rsa_out
    assert signed_from_rsa.headers == {"x-end-user-jwt": signed_from_rsa.token}

    ed_user_token: Final = jwt.encode(
        {
            "iss": _A2A_IDP_ISSUER,
            "aud": _A2A_IDP_AUDIENCE,
            "sub": "end-user-eddsa",
            "iat": _A2A_FIXED_NOW,
            "exp": _A2A_FIXED_NOW + 3600,
        },
        idp_ed,
        algorithm="EdDSA",
        headers={"kid": "idp-ed-1"},
    )
    signed_from_ed: Final = await signer.sign_a2a_request(
        user_api_key_dict=caller_auth,
        raw_token=ed_user_token,
        target_audience="loans_agent",
        target_header="Authorization",
    )
    assert signed_from_ed.headers == {"Authorization": f"Bearer {signed_from_ed.token}"}
    verified_ed_out: Final = jwt.decode(
        signed_from_ed.token,
        gateway_pub,
        algorithms=["RS256"],
        audience="loans_agent",
        issuer=_A2A_GATEWAY_ISSUER,
        options={"verify_exp": False, "verify_nbf": False},
    )
    assert verified_ed_out["sub"] == "end-user-eddsa"


@pytest.mark.asyncio
async def test_gateway_ed25519_signing_key_and_multi_signer_jwks_aggregation(
    monkeypatch: pytest.MonkeyPatch,
    respx_idp: respx.MockRouter,
) -> None:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer.mcp_jwt_signer import (
        get_all_mcp_jwt_jwks,
        get_all_mcp_jwt_signing_algorithms,
    )

    _freeze_clock(monkeypatch, lambda: float(_A2A_FIXED_NOW))
    idp_rsa: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    respx_idp.get(f"{_A2A_IDP_ISSUER}/.well-known/openid-configuration").respond(
        json={"jwks_uri": f"{_A2A_IDP_ISSUER}/jwks"}
    )
    respx_idp.get(f"{_A2A_IDP_ISSUER}/jwks").respond(
        json={"keys": [dict(_rsa_jwk_from_public_key(idp_rsa.public_key(), "idp-k1"))]}
    )

    gateway_ed_priv: Final = ed25519.Ed25519PrivateKey.generate()
    ed_pem: Final = gateway_ed_priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")

    monkeypatch.delenv("MCP_JWT_SIGNING_KEY", raising=False)
    rsa_signer: Final = _signer_mod.MCPJWTSigner(
        guardrail_name="rsa-signer",
        event_hook="pre_mcp_call",
        default_on=False,
        issuer=_A2A_GATEWAY_ISSUER,
    )

    monkeypatch.setenv("MCP_JWT_SIGNING_KEY", ed_pem)
    ed_signer_one: Final = _signer_mod.MCPJWTSigner(
        guardrail_name="ed-signer-1",
        event_hook="pre_mcp_call",
        default_on=True,
        issuer=_A2A_GATEWAY_ISSUER,
        access_token_discovery_uri=f"{_A2A_IDP_ISSUER}/.well-known/openid-configuration",
        verify_issuer=_A2A_IDP_ISSUER,
        verify_audience=_A2A_IDP_AUDIENCE,
    )
    ed_signer_dup: Final = _signer_mod.MCPJWTSigner(
        guardrail_name="ed-signer-2",
        event_hook="pre_mcp_call",
        default_on=False,
        issuer=_A2A_GATEWAY_ISSUER,
    )

    for signer in (rsa_signer, ed_signer_one, ed_signer_dup):
        litellm.logging_callback_manager.add_litellm_callback(signer)

    assert rsa_signer.signing_algorithm == "RS256"
    assert ed_signer_one.signing_algorithm == "EdDSA"
    assert ed_signer_dup.signing_algorithm == "EdDSA"

    ed_jwk: Final = ed_signer_one.get_jwks()["keys"][0]
    assert (ed_jwk["kty"], ed_jwk["crv"], ed_jwk["alg"]) == ("OKP", "Ed25519", "EdDSA")

    combined_jwks: Final = get_all_mcp_jwt_jwks()
    assert len(combined_jwks["keys"]) == 2
    assert {k["kid"] for k in combined_jwks["keys"]} == {
        rsa_signer.get_jwks()["keys"][0]["kid"],
        ed_jwk["kid"],
    }
    assert set(get_all_mcp_jwt_signing_algorithms()) == {"RS256", "EdDSA"}

    user_token: Final = jwt.encode(
        {
            "iss": _A2A_IDP_ISSUER,
            "aud": _A2A_IDP_AUDIENCE,
            "sub": "user-ed-gateway",
            "iat": _A2A_FIXED_NOW,
            "exp": _A2A_FIXED_NOW + 600,
        },
        idp_rsa,
        algorithm="RS256",
        headers={"kid": "idp-k1"},
    )
    signed: Final = await ed_signer_one.sign_a2a_request(
        user_api_key_dict=UserAPIKeyAuth(team_id="team-ed"),
        raw_token=user_token,
        target_audience="payments_agent",
    )
    decoded: Final = jwt.decode(
        signed.token,
        _reconstruct_public_key_from_jwk(ed_jwk),
        algorithms=["EdDSA"],
        audience="payments_agent",
        issuer=_A2A_GATEWAY_ISSUER,
        options={"verify_exp": False, "verify_nbf": False},
    )
    assert decoded["sub"] == "user-ed-gateway"


@pytest.mark.asyncio
async def test_sign_a2a_request_fail_closed_verification_matrix_and_log_redaction(
    monkeypatch: pytest.MonkeyPatch,
    respx_idp: respx.MockRouter,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from fastapi import HTTPException

    from litellm.proxy._types import UserAPIKeyAuth

    _freeze_clock(monkeypatch, lambda: float(_A2A_FIXED_NOW))
    idp_rsa: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    rogue_rsa: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    idp_pub_pem: Final = idp_rsa.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    respx_idp.get(f"{_A2A_IDP_ISSUER}/.well-known/openid-configuration").respond(
        json={"jwks_uri": f"{_A2A_IDP_ISSUER}/jwks"}
    )
    respx_idp.get(f"{_A2A_IDP_ISSUER}/jwks").respond(
        json={"keys": [dict(_rsa_jwk_from_public_key(idp_rsa.public_key(), "idp-k1"))]}
    )

    signer: Final = _make_a2a_signer(monkeypatch, required_claims=["sub", "email"])
    caller_auth: Final = UserAPIKeyAuth(user_id="litellm-caller-must-never-leak-to-sub", team_id="team-sup")

    base_claims: Final[Mapping[str, object]] = {
        "iss": _A2A_IDP_ISSUER,
        "aud": _A2A_IDP_AUDIENCE,
        "sub": "user-123",
        "email": "user@example.com",
        "iat": _A2A_FIXED_NOW,
        "exp": _A2A_FIXED_NOW + 300,
    }
    alg_none_header: Final = (
        base64.urlsafe_b64encode(b'{"alg":"none","typ":"JWT","kid":"idp-k1"}').rstrip(b"=").decode()
    )
    alg_none_body: Final = base64.urlsafe_b64encode(json.dumps(dict(base_claims)).encode()).rstrip(b"=").decode()
    alg_none_token: Final = f"{alg_none_header}.{alg_none_body}."
    hs256_confusion_token: Final = (
        base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT","kid":"idp-k1"}').rstrip(b"=").decode()
        + "."
        + alg_none_body
        + "."
        + base64.urlsafe_b64encode(idp_pub_pem[:32]).rstrip(b"=").decode()
    )

    invalid_tokens_401: Final[tuple[tuple[str, str | None], ...]] = (
        ("none-token", None),
        ("whitespace-token", "   "),
        ("opaque-without-introspection", "opaque_secret_token_value_991"),
        (
            "expired-jwt",
            jwt.encode(
                {**base_claims, "exp": _A2A_FIXED_NOW - 1}, idp_rsa, algorithm="RS256", headers={"kid": "idp-k1"}
            ),
        ),
        (
            "future-nbf-jwt",
            jwt.encode(
                {**base_claims, "nbf": _A2A_FIXED_NOW + 60}, idp_rsa, algorithm="RS256", headers={"kid": "idp-k1"}
            ),
        ),
        (
            "wrong-issuer",
            jwt.encode(
                {**base_claims, "iss": "https://wrong.example.com"},
                idp_rsa,
                algorithm="RS256",
                headers={"kid": "idp-k1"},
            ),
        ),
        (
            "wrong-audience",
            jwt.encode({**base_claims, "aud": "wrong-aud"}, idp_rsa, algorithm="RS256", headers={"kid": "idp-k1"}),
        ),
        (
            "untrusted-signature",
            jwt.encode(dict(base_claims), rogue_rsa, algorithm="RS256", headers={"kid": "idp-k1"}),
        ),
        (
            "unknown-kid",
            jwt.encode(dict(base_claims), idp_rsa, algorithm="RS256", headers={"kid": "unknown-kid"}),
        ),
        ("alg-none", alg_none_token),
        ("hs256-confusion", hs256_confusion_token),
    )

    for case_name, candidate_token in invalid_tokens_401:
        caplog.clear()
        with pytest.raises(HTTPException) as exc_info:
            await signer.sign_a2a_request(
                user_api_key_dict=caller_auth,
                raw_token=candidate_token,
                target_audience="loans_agent",
            )
        assert exc_info.value.status_code == 401, case_name
        if candidate_token and candidate_token.strip():
            assert candidate_token.strip() not in str(exc_info.value.detail), case_name
            assert candidate_token.strip() not in caplog.text, case_name

    missing_required_email_token: Final = jwt.encode(
        {k: v for k, v in base_claims.items() if k != "email"},
        idp_rsa,
        algorithm="RS256",
        headers={"kid": "idp-k1"},
    )
    with pytest.raises(HTTPException) as req_exc:
        await signer.sign_a2a_request(
            user_api_key_dict=caller_auth,
            raw_token=missing_required_email_token,
            target_audience="loans_agent",
        )
    assert req_exc.value.status_code == 403

    signer_no_required: Final = _make_a2a_signer(monkeypatch)
    missing_sub_token: Final = jwt.encode(
        {k: v for k, v in base_claims.items() if k != "sub"},
        idp_rsa,
        algorithm="RS256",
        headers={"kid": "idp-k1"},
    )
    with pytest.raises(HTTPException) as sub_exc:
        await signer_no_required.sign_a2a_request(
            user_api_key_dict=caller_auth,
            raw_token=missing_sub_token,
            target_audience="loans_agent",
        )
    assert sub_exc.value.status_code == 401

    signer_no_discovery: Final = _make_a2a_signer(monkeypatch, access_token_discovery_uri=None)
    valid_jwt: Final = jwt.encode(dict(base_claims), idp_rsa, algorithm="RS256", headers={"kid": "idp-k1"})
    with pytest.raises(HTTPException) as disc_exc:
        await signer_no_discovery.sign_a2a_request(
            user_api_key_dict=caller_auth,
            raw_token=valid_jwt,
            target_audience="loans_agent",
        )
    assert disc_exc.value.status_code == 401

    introspect_url: Final = f"{_A2A_IDP_ISSUER}/introspect"
    signer_introspect: Final = _make_a2a_signer(
        monkeypatch,
        access_token_discovery_uri=None,
        token_introspection_endpoint=introspect_url,
    )
    respx_idp.post(introspect_url).respond(status_code=200, json={"active": False})
    with pytest.raises(HTTPException) as inactive_exc:
        await signer_introspect.sign_a2a_request(
            user_api_key_dict=caller_auth,
            raw_token="opaque-inactive-val",
            target_audience="loans_agent",
        )
    assert inactive_exc.value.status_code == 401

    respx_idp.post(introspect_url).respond(status_code=500, json={"error": "idp_down"})
    with pytest.raises(HTTPException) as err_exc:
        await signer_introspect.sign_a2a_request(
            user_api_key_dict=caller_auth,
            raw_token="opaque-500-val",
            target_audience="loans_agent",
        )
    assert err_exc.value.status_code == 401


@pytest.mark.asyncio
async def test_sign_a2a_request_multi_hop_act_chain_ttl_clamping_and_replay_defenses(
    monkeypatch: pytest.MonkeyPatch,
    respx_idp: respx.MockRouter,
) -> None:
    from fastapi import HTTPException

    from litellm.caching import DualCache
    from litellm.proxy._types import UserAPIKeyAuth

    current_clock: Final[list[int]] = [_A2A_FIXED_NOW]  # mutable-ok: mutable clock cell controlled across hops
    _freeze_clock(monkeypatch, lambda: float(current_clock[0]))

    idp_rsa: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    disc_route: Final = respx_idp.get(f"{_A2A_IDP_ISSUER}/.well-known/openid-configuration").respond(
        json={"jwks_uri": f"{_A2A_IDP_ISSUER}/jwks"}
    )
    jwks_route: Final = respx_idp.get(f"{_A2A_IDP_ISSUER}/jwks").respond(
        json={"keys": [dict(_rsa_jwk_from_public_key(idp_rsa.public_key(), "idp-k1"))]}
    )

    signer: Final = _make_a2a_signer(
        monkeypatch,
        max_act_chain_depth=3,
        required_claims=["sub", "acr"],
        optional_claims=["groups"],
        ttl_seconds=300,
    )

    idp_token: Final = jwt.encode(
        {
            "iss": _A2A_IDP_ISSUER,
            "aud": _A2A_IDP_AUDIENCE,
            "sub": "user-123",
            "acr": "urn:mfa",
            "groups": ["finance", "approvers"],
            "iat": _A2A_FIXED_NOW,
            "exp": _A2A_FIXED_NOW + 45,
        },
        idp_rsa,
        algorithm="RS256",
        headers={"kid": "idp-k1"},
    )

    hop1: Final = await signer.sign_a2a_request(
        user_api_key_dict=UserAPIKeyAuth(team_id="team-sup"),
        raw_token=idp_token,
        target_audience="loans_agent",
    )
    assert (hop1.claims["aud"], hop1.claims["sub"]) == ("loans_agent", "user-123")
    assert hop1.claims["act"] == {"sub": "team-sup"}
    assert hop1.claims["groups"] == ["finance", "approvers"]
    assert "acr" not in hop1.claims
    assert hop1.claims["exp"] == _A2A_FIXED_NOW + 45
    idp_calls_after_hop1: Final = disc_route.call_count + jwks_route.call_count

    with pytest.raises(HTTPException) as self_replay_exc:
        await signer.sign_a2a_request(
            user_api_key_dict=UserAPIKeyAuth(team_id="team-loans"),
            raw_token=hop1.token,
            target_audience="loans_agent",
        )
    assert self_replay_exc.value.status_code == 401

    with pytest.raises(HTTPException) as wrong_caller_exc:
        await signer.sign_a2a_request(
            user_api_key_dict=UserAPIKeyAuth(team_id="team-other", agent_id="rogue_agent"),
            raw_token=hop1.token,
            target_audience="payments_agent",
            caller_agent_audiences=frozenset({"rogue_agent"}),
        )
    assert wrong_caller_exc.value.status_code == 401

    current_clock[0] = _A2A_FIXED_NOW + 30
    hop2: Final = await signer.sign_a2a_request(
        user_api_key_dict=UserAPIKeyAuth(team_id="team-loans", agent_id="loans_agent"),
        raw_token=hop1.token,
        target_audience="payments_agent",
        caller_agent_audiences=frozenset({"loans_agent"}),
    )
    assert disc_route.call_count + jwks_route.call_count == idp_calls_after_hop1
    assert (hop2.claims["aud"], hop2.claims["sub"]) == ("payments_agent", "user-123")
    assert hop2.claims["act"] == {"sub": "team-loans", "act": {"sub": "team-sup"}}
    assert hop2.claims["groups"] == ["finance", "approvers"]
    assert hop2.claims["exp"] == _A2A_FIXED_NOW + 45

    hop3: Final = await signer.sign_a2a_request(
        user_api_key_dict=UserAPIKeyAuth(team_id="team-payments", agent_id="payments_agent"),
        raw_token=hop2.token,
        target_audience="ledger_agent",
        caller_agent_audiences=frozenset({"payments_agent"}),
    )
    assert hop3.claims["act"] == {
        "sub": "team-payments",
        "act": {"sub": "team-loans", "act": {"sub": "team-sup"}},
    }
    assert hop3.claims["groups"] == ["finance", "approvers"]

    with pytest.raises(HTTPException) as depth_exc:
        await signer.sign_a2a_request(
            user_api_key_dict=UserAPIKeyAuth(team_id="team-ledger", agent_id="ledger_agent"),
            raw_token=hop3.token,
            target_audience="archive_agent",
            caller_agent_audiences=frozenset({"ledger_agent"}),
        )
    assert depth_exc.value.status_code == 401

    mcp_hook_out: Final = await signer.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(user_id="user-123", team_id="team-sup"),
        cache=DualCache(),
        data={"mcp_tool_name": "read_doc", "incoming_bearer_token": idp_token},
        call_type="call_mcp_tool",
    )
    assert isinstance(mcp_hook_out, dict)
    mcp_token: Final = str(mcp_hook_out["extra_headers"]["Authorization"]).removeprefix("Bearer ")
    with pytest.raises(HTTPException) as mcp_replay_exc:
        await signer.sign_a2a_request(
            user_api_key_dict=UserAPIKeyAuth(team_id="team-sup", agent_id="loans_agent"),
            raw_token=mcp_token,
            target_audience="payments_agent",
            caller_agent_audiences=frozenset({"loans_agent", signer.audience}),
        )
    assert mcp_replay_exc.value.status_code == 401

    import functools

    seed_act: Final[Mapping[str, object]] = {"sub": "leaf"}
    deep_hostile_act: Final[Mapping[str, object]] = functools.reduce(
        lambda acc, level: {"sub": f"actor-{level}", "act": acc},
        range(500),
        seed_act,
    )

    for bad_act in ("not-an-object", {}, {"sub": 123}, {"sub": "  "}, deep_hostile_act):
        malformed_act_token = jwt.encode(
            {
                "iss": _A2A_IDP_ISSUER,
                "aud": _A2A_IDP_AUDIENCE,
                "sub": "user-123",
                "acr": "urn:mfa",
                "act": bad_act,
                "iat": _A2A_FIXED_NOW,
                "exp": _A2A_FIXED_NOW + 300,
            },
            idp_rsa,
            algorithm="RS256",
            headers={"kid": "idp-k1"},
        )
        with pytest.raises(HTTPException) as bad_act_exc:
            await signer.sign_a2a_request(
                user_api_key_dict=UserAPIKeyAuth(team_id="team-sup"),
                raw_token=malformed_act_token,
                target_audience="loans_agent",
            )
        assert bad_act_exc.value.status_code == 401


@pytest.mark.asyncio
@pytest.mark.parametrize("allowed_scopes", [None, [], ["a2a:invoke"]])
async def test_mcp_minted_token_is_rejected_as_a2a_end_user_token(
    monkeypatch: pytest.MonkeyPatch,
    respx_idp: respx.MockRouter,
    allowed_scopes: list[str] | None,
) -> None:
    from fastapi import HTTPException

    from litellm.caching import DualCache
    from litellm.proxy._types import UserAPIKeyAuth

    _freeze_clock(monkeypatch, lambda: float(_A2A_FIXED_NOW))
    idp_rsa: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    respx_idp.get(f"{_A2A_IDP_ISSUER}/.well-known/openid-configuration").respond(
        json={"jwks_uri": f"{_A2A_IDP_ISSUER}/jwks"}
    )
    respx_idp.get(f"{_A2A_IDP_ISSUER}/jwks").respond(
        json={"keys": [dict(_rsa_jwk_from_public_key(idp_rsa.public_key(), "idp-k1"))]}
    )
    signer: Final = _make_a2a_signer(monkeypatch, allowed_scopes=allowed_scopes)
    idp_token: Final = jwt.encode(
        {
            "iss": _A2A_IDP_ISSUER,
            "aud": _A2A_IDP_AUDIENCE,
            "sub": "user-123",
            "iat": _A2A_FIXED_NOW,
            "exp": _A2A_FIXED_NOW + 300,
        },
        idp_rsa,
        algorithm="RS256",
        headers={"kid": "idp-k1"},
    )
    hook_out: Final = await signer.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(user_id="user-123", team_id="team-sup"),
        cache=DualCache(),
        data={"mcp_tool_name": "read_doc", "incoming_bearer_token": idp_token},
        call_type="call_mcp_tool",
    )
    assert isinstance(hook_out, dict)
    mcp_token: Final = str(hook_out["extra_headers"]["Authorization"]).removeprefix("Bearer ")

    with pytest.raises(HTTPException) as exc_info:
        await signer.sign_a2a_request(
            user_api_key_dict=UserAPIKeyAuth(team_id="team-sup", agent_id="loans_agent"),
            raw_token=mcp_token,
            target_audience="payments_agent",
            caller_agent_audiences=frozenset({"loans_agent", signer.audience}),
        )
    assert exc_info.value.status_code == 401


@pytest.mark.asyncio
async def test_multi_hop_a2a_chain_succeeds_when_shared_signer_allows_mcp_scopes(
    monkeypatch: pytest.MonkeyPatch,
    respx_idp: respx.MockRouter,
) -> None:
    from litellm.proxy._types import UserAPIKeyAuth

    _freeze_clock(monkeypatch, lambda: float(_A2A_FIXED_NOW))
    idp_rsa: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    respx_idp.get(f"{_A2A_IDP_ISSUER}/.well-known/openid-configuration").respond(
        json={"jwks_uri": f"{_A2A_IDP_ISSUER}/jwks"}
    )
    respx_idp.get(f"{_A2A_IDP_ISSUER}/jwks").respond(
        json={"keys": [dict(_rsa_jwk_from_public_key(idp_rsa.public_key(), "idp-k1"))]}
    )
    signer: Final = _make_a2a_signer(monkeypatch, allowed_scopes=["mcp:read"])
    idp_token: Final = jwt.encode(
        {
            "iss": _A2A_IDP_ISSUER,
            "aud": _A2A_IDP_AUDIENCE,
            "sub": "user-123",
            "iat": _A2A_FIXED_NOW,
            "exp": _A2A_FIXED_NOW + 300,
        },
        idp_rsa,
        algorithm="RS256",
        headers={"kid": "idp-k1"},
    )

    hop1: Final = await signer.sign_a2a_request(
        user_api_key_dict=UserAPIKeyAuth(team_id="team-sup"),
        raw_token=idp_token,
        target_audience="loans_agent",
    )
    assert jwt.get_unverified_header(hop1.token)["typ"] == _signer_mod.A2A_JWT_TYP
    hop2: Final = await signer.sign_a2a_request(
        user_api_key_dict=UserAPIKeyAuth(team_id="team-loans", agent_id="loans_agent"),
        raw_token=hop1.token,
        target_audience="payments_agent",
        caller_agent_audiences=frozenset({"loans_agent"}),
    )
    assert (hop2.claims["aud"], hop2.claims["sub"]) == ("payments_agent", "user-123")
    assert hop2.claims["act"] == {"sub": "team-loans", "act": {"sub": "team-sup"}}


def _mock_a2a_idp_with_keys(respx_mock: respx.MockRouter, keys: Mapping[str, rsa.RSAPrivateKey]) -> None:
    respx_mock.get(f"{_A2A_IDP_ISSUER}/.well-known/openid-configuration").respond(
        json={"jwks_uri": f"{_A2A_IDP_ISSUER}/jwks.json"}
    )
    respx_mock.get(f"{_A2A_IDP_ISSUER}/jwks.json").respond(
        json={"keys": [dict(_rsa_jwk_from_public_key(key.public_key(), kid)) for kid, key in keys.items()]}
    )


def _idp_token(
    key: rsa.RSAPrivateKey,
    *,
    kid: str | None,
    include_exp: bool = True,
) -> str:
    claims: Final[dict[str, object]] = {  # mutable-ok: optional exp is added conditionally
        "iss": _A2A_IDP_ISSUER,
        "aud": _A2A_IDP_AUDIENCE,
        "sub": "user-123",
    }
    if include_exp:
        claims["exp"] = _A2A_FIXED_NOW + 3600
    return jwt.encode(claims, key, algorithm="RS256", headers={"kid": kid} if kid else None)


def _a2a_hop_token_minted_without_audience_checks(signer: "_signer_mod.MCPJWTSigner", audience: str) -> str:
    return signer._sign_jwt(
        {
            "iss": signer.issuer,
            "aud": audience,
            "sub": "user-123",
            "act": {"sub": "team-sup"},
            "iat": _A2A_FIXED_NOW,
            "nbf": _A2A_FIXED_NOW,
            "exp": _A2A_FIXED_NOW + 300,
        },
        typ=_signer_mod.A2A_JWT_TYP,
    )


@pytest.fixture
def _clean_signer_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _signer_mod._jwks_cache.clear()


@pytest.mark.asyncio
@pytest.mark.usefixtures("_clean_signer_state")
async def test_a2a_idp_jwt_with_kid_exp_audience_and_issuer_is_accepted(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    first: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    second: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    _freeze_clock(monkeypatch, lambda: float(_A2A_FIXED_NOW))
    _mock_a2a_idp_with_keys(respx_mock, {"k1": first, "k2": second})
    signer: Final = _make_a2a_signer(monkeypatch)

    verified: Final = await signer._verify_a2a_incoming_token(
        _idp_token(second, kid="k2"), target_audience="loans_agent"
    )

    assert verified.claims["sub"] == "user-123"


@pytest.mark.asyncio
@pytest.mark.usefixtures("_clean_signer_state")
@pytest.mark.parametrize(
    "scenario",
    ["missing_exp", "no_verify_audience", "no_verify_issuer", "multi_key_without_kid"],
)
async def test_a2a_idp_jwt_verification_fails_closed_with_401(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, scenario: str
) -> None:
    from fastapi import HTTPException

    first: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    second: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    keys: Final = {"k1": first, "k2": second} if scenario == "multi_key_without_kid" else {"k1": first}
    _freeze_clock(monkeypatch, lambda: float(_A2A_FIXED_NOW))
    _mock_a2a_idp_with_keys(respx_mock, keys)
    signer: Final = _make_a2a_signer(monkeypatch)
    if scenario == "no_verify_audience":
        monkeypatch.setattr(signer, "verify_audience", None)
    if scenario == "no_verify_issuer":
        monkeypatch.setattr(signer, "verify_issuer", None)
    token: Final = _idp_token(
        first,
        kid=None if scenario == "multi_key_without_kid" else "k1",
        include_exp=scenario != "missing_exp",
    )

    with pytest.raises(HTTPException) as rejected:
        await signer._verify_a2a_incoming_token(token, target_audience="loans_agent")

    assert rejected.value.status_code == 401


@pytest.mark.asyncio
@pytest.mark.usefixtures("_clean_signer_state")
async def test_mcp_idp_jwt_verification_still_accepts_token_without_exp_and_audience(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    _mock_a2a_idp_with_keys(respx_mock, {"k1": key})
    signer: Final = _make_a2a_signer(monkeypatch)
    monkeypatch.setattr(signer, "verify_audience", None)

    claims: Final = await signer._verify_incoming_jwt(_idp_token(key, kid="k1", include_exp=False))

    assert claims["sub"] == "user-123"


@pytest.mark.usefixtures("_clean_signer_state")
def test_unregistered_signer_is_dropped_from_active_signers_and_jwks(monkeypatch: pytest.MonkeyPatch) -> None:
    registered: Final = _make_a2a_signer(monkeypatch)
    litellm.logging_callback_manager.add_litellm_callback(registered)
    stale: Final = _signer_mod.MCPJWTSigner(
        guardrail_name="stale-signer",
        event_hook="pre_mcp_call",
        default_on=True,
        issuer=_A2A_GATEWAY_ISSUER,
    )
    stale_kids: Final = {jwk["kid"] for jwk in stale.get_jwks()["keys"]}
    registered_kids: Final = {jwk["kid"] for jwk in registered.get_jwks()["keys"]}

    assert _signer_mod.get_active_mcp_jwt_signers() == (registered,)
    published_kids: Final = {jwk["kid"] for jwk in _signer_mod.get_all_mcp_jwt_jwks()["keys"]}
    assert published_kids == registered_kids
    assert not published_kids & stale_kids


@pytest.mark.asyncio
@pytest.mark.usefixtures("_clean_signer_state")
async def test_deleting_the_last_signer_stops_signing_and_drops_its_key_from_jwks() -> None:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.guardrails.guardrail_registry import InMemoryGuardrailHandler
    from litellm.types.guardrails import LitellmParams

    handler: Final = InMemoryGuardrailHandler()
    handler.initialize_guardrail(
        {
            "guardrail_id": "jwt-signer-id",
            "guardrail_name": "jwt-signer",
            "litellm_params": LitellmParams(guardrail="mcp_jwt_signer", mode="pre_mcp_call", default_on=True),
        }
    )
    caller: Final = UserAPIKeyAuth(api_key="hashed-key", user_id="alice")
    signed_before: Final = await _signer_mod.inject_mcp_jwt_headers_for_upstream(caller, for_list_tools=True)
    published_before: Final = _signer_mod.get_all_mcp_jwt_jwks()["keys"]

    handler.delete_in_memory_guardrail("jwt-signer-id")

    signed_after: Final = await _signer_mod.inject_mcp_jwt_headers_for_upstream(caller, for_list_tools=True)
    assert ("Authorization" in signed_before, len(published_before)) == (True, 1)
    assert ("Authorization" in signed_after, _signer_mod.get_all_mcp_jwt_jwks()["keys"]) == (False, [])


def _stored_signer_row(**options: object) -> Guardrail:
    return {
        "guardrail_id": "jwt-signer-id",
        "guardrail_name": "jwt-signer",
        "litellm_params": {"guardrail": "mcp_jwt_signer", "mode": "pre_mcp_call", "default_on": True, **options},
    }


@pytest.fixture
def proxy_log(caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
    from litellm._logging import verbose_proxy_logger

    caplog.set_level(logging.INFO, logger=verbose_proxy_logger.name)
    verbose_proxy_logger.addHandler(caplog.handler)
    try:
        yield caplog
    finally:
        verbose_proxy_logger.removeHandler(caplog.handler)


_INVALID_STORED_OPTIONS: Final = pytest.mark.parametrize(
    ("option", "value"), [("debug_headers", "enabled"), ("audience", []), ("a2a_target_header", "bad header")]
)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_clean_signer_state")
@_INVALID_STORED_OPTIONS
@pytest.mark.parametrize("load", ["db", "config"])
async def test_signer_loaded_with_an_invalid_option_refuses_to_sign_and_publishes_no_key(
    proxy_log: pytest.LogCaptureFixture, load: str, option: str, value: object
) -> None:
    from fastapi import HTTPException

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.guardrails.guardrail_registry import InMemoryGuardrailHandler

    handler: Final = InMemoryGuardrailHandler()
    if load == "db":
        handler.sync_guardrail_from_db(_stored_signer_row(**{option: value}))
    else:
        handler.initialize_guardrail(_stored_signer_row(**{option: value}), source="config")
    caller: Final = UserAPIKeyAuth(api_key="hashed-key", user_id="alice", team_id="team-sup")

    with pytest.raises(HTTPException) as listing_exc:
        await _signer_mod.inject_mcp_jwt_headers_for_upstream(caller, for_list_tools=True)
    with pytest.raises(HTTPException) as a2a_exc:
        await _signer_mod.get_active_mcp_jwt_signers()[0].sign_a2a_request(
            user_api_key_dict=caller, raw_token="opaque-end-user-token", target_audience="loans_agent"
        )

    assert (listing_exc.value.status_code, a2a_exc.value.status_code) == (500, 500)
    assert option not in str(listing_exc.value.detail)
    assert option in proxy_log.text
    assert await _published_discovery() == ([], None)


@pytest.mark.usefixtures("_clean_signer_state")
def test_refusing_signer_still_redacts_its_custom_token_headers() -> None:
    from litellm.proxy.guardrails.guardrail_registry import InMemoryGuardrailHandler
    from litellm.proxy.litellm_pre_call_utils import redact_credential_headers

    InMemoryGuardrailHandler().sync_guardrail_from_db(
        {
            "guardrail_id": "jwt-signer-id",
            "guardrail_name": "jwt-signer",
            "litellm_params": {
                "guardrail": "mcp_jwt_signer",
                "mode": "pre_a2a_call",
                "default_on": True,
                "ttl_seconds": 0,
                "a2a_target_header": "x-my-assertion",
                "end_user_token_header": "x-my-user-token",
            },
        }
    )
    sent: Final = {"x-my-user-token": "user-value", "x-my-assertion": "gateway-value", "x-trace": "trace-value"}

    redacted: Final = redact_credential_headers(sent)

    assert redacted["x-trace"] == "trace-value"
    assert "user-value" not in redacted.values()
    assert "gateway-value" not in redacted.values()


@pytest.mark.usefixtures("_clean_signer_state")
@_INVALID_STORED_OPTIONS
def test_config_signer_with_an_invalid_option_stops_startup_when_invalid_guardrails_must_fail(
    option: str, value: object
) -> None:
    from litellm.proxy.guardrails.guardrail_registry import InMemoryGuardrailHandler
    from litellm.proxy.guardrails.init_guardrails import GuardrailInitializationError, init_guardrails_v2

    with (
        patch("litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER", InMemoryGuardrailHandler()),
        pytest.raises(GuardrailInitializationError, match=option),
    ):
        init_guardrails_v2([_stored_signer_row(**{option: value})], fail_on_invalid_guardrail=True)

    assert _signer_mod.get_active_mcp_jwt_signers() == ()


async def _published_discovery() -> tuple[object, object]:
    from fastapi import Request

    from litellm.proxy.mcp_server.discoverable_endpoints import jwks_json, openid_configuration

    request: Final = MagicMock(spec=Request)
    request.base_url = "https://llm.example.com/"
    request.headers = {}
    jwks: Final = json.loads(bytes((await jwks_json(request)).body))
    openid: Final = await openid_configuration(request)
    return jwks["keys"], openid.get("jwks_uri")


async def _admin_write(write: str, invalid: Guardrail, option: str, value: object) -> None:
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.guardrails.guardrail_endpoints import (
        CreateGuardrailRequest,
        UpdateGuardrailRequest,
        create_guardrail,
        patch_guardrail,
        update_guardrail,
    )
    from litellm.types.guardrails import PatchGuardrailRequest

    admin: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    writes: Final = {
        "create": lambda: create_guardrail(CreateGuardrailRequest(guardrail=invalid), user_api_key_dict=admin),
        "put": lambda: update_guardrail(
            "jwt-signer-id", UpdateGuardrailRequest(guardrail=invalid), user_api_key_dict=admin
        ),
        "patch": lambda: patch_guardrail(
            "jwt-signer-id", PatchGuardrailRequest(litellm_params={option: value}), user_api_key_dict=admin
        ),
    }
    await writes[write]()


@pytest.mark.asyncio
@pytest.mark.usefixtures("_clean_signer_state")
@_INVALID_STORED_OPTIONS
@pytest.mark.parametrize(("write", "status_code"), [("create", 400), ("put", 422), ("patch", 422)])
async def test_admin_write_with_an_invalid_signer_option_is_rejected_before_it_is_saved(
    write: str, status_code: int, option: str, value: object
) -> None:
    from fastapi import HTTPException

    from litellm.proxy.guardrails.guardrail_registry import InMemoryGuardrailHandler

    registry: Final = MagicMock(
        get_guardrail_by_id_from_db=AsyncMock(return_value=_stored_signer_row()),
        add_guardrail_to_db=AsyncMock(),
        update_guardrail_in_db=AsyncMock(),
    )
    with (
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY", registry),
        patch("litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER", InMemoryGuardrailHandler()),
        pytest.raises(HTTPException) as exc,
    ):
        await _admin_write(write, _stored_signer_row(**{option: value}), option, value)

    assert exc.value.status_code == status_code
    assert option in str(exc.value.detail)
    assert (registry.add_guardrail_to_db.await_count, registry.update_guardrail_in_db.await_count) == (0, 0)
    assert _signer_mod.get_active_mcp_jwt_signers() == ()


@pytest.mark.asyncio
@pytest.mark.usefixtures("_clean_signer_state")
@_INVALID_STORED_OPTIONS
async def test_db_poll_of_a_signer_row_turned_invalid_refuses_to_sign_like_a_fresh_instance(
    proxy_log: pytest.LogCaptureFixture, option: str, value: object
) -> None:
    from fastapi import HTTPException

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.guardrails.guardrail_registry import InMemoryGuardrailHandler

    handler: Final = InMemoryGuardrailHandler()
    handler.sync_guardrail_from_db(_stored_signer_row())
    caller: Final = UserAPIKeyAuth(api_key="hashed-key", user_id="alice")
    assert "Authorization" in await _signer_mod.inject_mcp_jwt_headers_for_upstream(caller, for_list_tools=True)
    assert "MCPJWTSigner initialized" in proxy_log.text
    proxy_log.clear()

    handler.sync_guardrail_from_db(_stored_signer_row(**{option: value}))
    handler.sync_guardrail_from_db(_stored_signer_row(**{option: value}))

    with pytest.raises(HTTPException) as listing_exc:
        await _signer_mod.inject_mcp_jwt_headers_for_upstream(caller, for_list_tools=True)
    assert listing_exc.value.status_code == 500
    assert option not in str(listing_exc.value.detail)
    assert option in proxy_log.text
    assert "MCPJWTSigner initialized" not in proxy_log.text
    assert len(_signer_mod.get_active_mcp_jwt_signers()) == 1
    assert await _published_discovery() == ([], None)


def _unusable_signing_key(key: str, missing_dir: pathlib.Path) -> str:
    pkcs8: Final = serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8
    keys: Final[Mapping[str, Callable[[], str]]] = {
        "ec": lambda: (
            ec.generate_private_key(ec.SECP256R1()).private_bytes(*pkcs8, serialization.NoEncryption()).decode()
        ),
        "encrypted_rsa": lambda: (
            rsa.generate_private_key(public_exponent=65537, key_size=2048)
            .private_bytes(*pkcs8, serialization.BestAvailableEncryption(b"passphrase"))
            .decode()
        ),
        "missing_file": lambda: f"file://{missing_dir / 'signing-key.pem'}",
    }
    return keys[key]()


_UNUSABLE_SIGNING_KEYS: Final = pytest.mark.parametrize("key", ["ec", "encrypted_rsa", "missing_file"])


@pytest.mark.usefixtures("_clean_signer_state")
@_UNUSABLE_SIGNING_KEYS
def test_config_signer_with_an_unusable_signing_key_stops_startup_when_invalid_guardrails_must_fail(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, key: str
) -> None:
    from litellm.proxy.guardrails.guardrail_registry import InMemoryGuardrailHandler
    from litellm.proxy.guardrails.init_guardrails import GuardrailInitializationError, init_guardrails_v2

    monkeypatch.setenv("MCP_JWT_SIGNING_KEY", _unusable_signing_key(key, tmp_path))
    with (
        patch("litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER", InMemoryGuardrailHandler()),
        pytest.raises(GuardrailInitializationError) as exc,
    ):
        init_guardrails_v2([_stored_signer_row()], fail_on_invalid_guardrail=True)

    assert "MCP_JWT_SIGNING_KEY" in redact_secrets(str(exc.value))
    assert _signer_mod.get_active_mcp_jwt_signers() == ()


@pytest.mark.asyncio
@pytest.mark.usefixtures("_clean_signer_state")
@_UNUSABLE_SIGNING_KEYS
@pytest.mark.parametrize("load", ["db", "config"])
async def test_signer_with_an_unusable_signing_key_refuses_to_sign_and_publishes_no_key(
    monkeypatch: pytest.MonkeyPatch, proxy_log: pytest.LogCaptureFixture, tmp_path: pathlib.Path, load: str, key: str
) -> None:
    from fastapi import HTTPException

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.guardrails.guardrail_registry import InMemoryGuardrailHandler

    monkeypatch.setenv("MCP_JWT_SIGNING_KEY", _unusable_signing_key(key, tmp_path))
    handler: Final = InMemoryGuardrailHandler()
    if load == "db":
        handler.sync_guardrail_from_db(_stored_signer_row())
    else:
        handler.initialize_guardrail(_stored_signer_row(), source="config")

    with pytest.raises(HTTPException) as listing_exc:
        await _signer_mod.inject_mcp_jwt_headers_for_upstream(
            UserAPIKeyAuth(api_key="hashed-key", user_id="alice"), for_list_tools=True
        )

    assert listing_exc.value.status_code == 500
    assert "MCP_JWT_SIGNING_KEY" not in str(listing_exc.value.detail)
    assert "MCP_JWT_SIGNING_KEY" in proxy_log.text
    assert str(tmp_path) not in str(listing_exc.value.detail)
    assert await _published_discovery() == ([], None)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_clean_signer_state")
@_UNUSABLE_SIGNING_KEYS
async def test_admin_create_of_a_signer_with_an_unusable_signing_key_is_rejected_before_it_is_saved(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, key: str
) -> None:
    from fastapi import HTTPException

    from litellm.proxy.guardrails.guardrail_registry import InMemoryGuardrailHandler

    monkeypatch.setenv("MCP_JWT_SIGNING_KEY", _unusable_signing_key(key, tmp_path))
    registry: Final = MagicMock(add_guardrail_to_db=AsyncMock())
    with (
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY", registry),
        patch("litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER", InMemoryGuardrailHandler()),
        pytest.raises(HTTPException) as exc,
    ):
        await _admin_write("create", _stored_signer_row(), "ttl_seconds", 120)

    assert exc.value.status_code == 400
    assert "MCP_JWT_SIGNING_KEY" in str(exc.value.detail)
    assert registry.add_guardrail_to_db.await_count == 0
    assert _signer_mod.get_active_mcp_jwt_signers() == ()


async def _stored_bad_row_patch(option: str, value: object, *, resends_stored: bool, **changes: object) -> None:
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.guardrails.guardrail_endpoints import patch_guardrail
    from litellm.types.guardrails import PatchGuardrailRequest

    resent: Final = {"guardrail": "mcp_jwt_signer", "mode": "pre_mcp_call", option: value} if resends_stored else {}
    await patch_guardrail(
        "jwt-signer-id",
        PatchGuardrailRequest(litellm_params={**resent, **changes}),
        user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("_clean_signer_state")
@_INVALID_STORED_OPTIONS
@pytest.mark.parametrize("resends_stored", [False, True])
async def test_admin_can_switch_off_default_on_for_a_stored_signer_with_an_invalid_option(
    option: str, value: object, resends_stored: bool
) -> None:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.guardrails.guardrail_registry import InMemoryGuardrailHandler

    stored: Final = _stored_signer_row(**{option: value})
    registry: Final = MagicMock(
        get_guardrail_by_id_from_db=AsyncMock(return_value=stored),
        update_guardrail_in_db=AsyncMock(side_effect=lambda **saved: saved["guardrail"]),
    )
    handler: Final = InMemoryGuardrailHandler()
    handler.sync_guardrail_from_db(stored)
    with (
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY", registry),
        patch("litellm.proxy.guardrails.guardrail_registry.IN_MEMORY_GUARDRAIL_HANDLER", handler),
    ):
        await _stored_bad_row_patch(option, value, resends_stored=resends_stored, default_on=False)

    assert registry.update_guardrail_in_db.await_args.kwargs["guardrail"]["litellm_params"].default_on is False
    assert "Authorization" not in await _signer_mod.inject_mcp_jwt_headers_for_upstream(
        UserAPIKeyAuth(api_key="hashed-key", user_id="alice"), for_list_tools=True
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("_clean_signer_state")
@_INVALID_STORED_OPTIONS
@pytest.mark.parametrize("resends_stored", [False, True])
@pytest.mark.parametrize(
    "changes", [{"default_on": False, "ttl_seconds": 120}, {"default_on": True}], ids=["another_option", "switch_on"]
)
async def test_admin_patch_that_does_not_only_switch_off_a_stored_signer_with_an_invalid_option_is_rejected(
    option: str, value: object, resends_stored: bool, changes: Mapping[str, object]
) -> None:
    from fastapi import HTTPException

    registry: Final = MagicMock(
        get_guardrail_by_id_from_db=AsyncMock(return_value=_stored_signer_row(default_on=False, **{option: value})),
        update_guardrail_in_db=AsyncMock(),
    )
    with (
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY", registry),
        pytest.raises(HTTPException) as exc,
    ):
        await _stored_bad_row_patch(option, value, resends_stored=resends_stored, **changes)

    assert exc.value.status_code == 422
    assert option in str(exc.value.detail)
    assert registry.update_guardrail_in_db.await_count == 0


@pytest.mark.asyncio
@pytest.mark.usefixtures("_clean_signer_state")
@pytest.mark.parametrize("option", ["ttl_seconds", "max_act_chain_depth"])
async def test_admin_patch_that_turns_a_stored_number_into_a_boolean_is_rejected(option: str) -> None:
    from fastapi import HTTPException

    registry: Final = MagicMock(
        get_guardrail_by_id_from_db=AsyncMock(return_value=_stored_signer_row(**{option: 1})),
        update_guardrail_in_db=AsyncMock(),
    )
    with (
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.guardrails.guardrail_endpoints.GUARDRAIL_REGISTRY", registry),
        pytest.raises(HTTPException) as exc,
    ):
        await _admin_write("patch", _stored_signer_row(), option, True)

    assert exc.value.status_code == 422
    assert option in str(exc.value.detail)
    assert registry.update_guardrail_in_db.await_count == 0


@pytest.mark.parametrize("option", ["a2a_target_header", "end_user_token_header"])
@pytest.mark.parametrize("header_name", ["bad header", "Connection", "X-LiteLLM-Signed"])
def test_signer_rejects_an_unusable_header_name(option: str, header_name: str) -> None:
    with pytest.raises(ValueError, match=r"(?i)header name"):
        _make_signer(**{option: header_name})


def _verified_idp_claims(exp: float | None = None) -> "_signer_mod._VerifiedIncomingToken":
    return _signer_mod._VerifiedIncomingToken(
        claims={
            "iss": _A2A_IDP_ISSUER,
            "aud": _A2A_IDP_AUDIENCE,
            "sub": "user-123",
            **({} if exp is None else {"exp": exp}),
        },
        is_gateway_chain=False,
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("_clean_signer_state")
@pytest.mark.parametrize(
    ("verify_audience", "verify_issuer", "accepted"),
    [
        ([_A2A_IDP_AUDIENCE, "other-aud"], [_A2A_IDP_ISSUER, "https://other.example.com"], True),
        (["other-aud"], [_A2A_IDP_ISSUER], False),
        ([_A2A_IDP_AUDIENCE], ["https://other.example.com"], False),
    ],
)
async def test_idp_verification_enforces_list_valued_audience_and_issuer(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    verify_audience: list[str],  # mutable-ok: parametrized signer config
    verify_issuer: list[str],  # mutable-ok: parametrized signer config
    accepted: bool,
) -> None:
    key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    _freeze_clock(monkeypatch, lambda: float(_A2A_FIXED_NOW))
    _mock_a2a_idp_with_keys(respx_mock, {"k1": key})
    signer: Final = _make_a2a_signer(monkeypatch)
    monkeypatch.setattr(signer, "verify_audience", verify_audience)
    monkeypatch.setattr(signer, "verify_issuer", verify_issuer)
    token: Final = _idp_token(key, kid="k1")

    if accepted:
        assert (await signer._verify_incoming_jwt(token, strict=True))["sub"] == "user-123"
        return
    with pytest.raises(jwt.PyJWTError):
        await signer._verify_incoming_jwt(token, strict=True)


def test_initialize_guardrail_keeps_list_valued_audience_and_issuer(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer import initialize_guardrail
    from litellm.types.guardrails import Guardrail, LitellmParams

    monkeypatch.setattr(litellm, "callbacks", [])
    params: Final = LitellmParams(
        guardrail="mcp_jwt_signer",
        mode="pre_mcp_call",
        default_on=False,
        verify_audience=["api://a", "api://b"],
        verify_issuer=["https://idp-1.example.com", "https://idp-2.example.com"],
    )
    spec: Final[Guardrail] = {"guardrail_name": "list-verify", "litellm_params": params}

    signer: Final = initialize_guardrail(params, spec)

    assert signer.verify_audience == ("api://a", "api://b")
    assert signer.verify_issuer == ("https://idp-1.example.com", "https://idp-2.example.com")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("verify_audience", 7),
        ("verify_audience", []),
        ("verify_audience", ""),
        ("verify_audience", ["api://a", 3]),
        ("verify_issuer", {"iss": "x"}),
        ("verify_issuer", []),
        ("verify_issuer", ""),
        ("issuer", ["https://gateway-1.example.com", "https://gateway-2.example.com"]),
        ("audience", 5),
        ("audience", []),
        ("audience", ""),
        ("ttl_seconds", float("inf")),
        ("ttl_seconds", True),
        ("channel_token_ttl", "soon"),
        ("channel_token_ttl", False),
        ("max_act_chain_depth", [3]),
        ("max_act_chain_depth", True),
        ("debug_headers", "sometimes"),
        ("add_claims", '{"tenant": "acme"}'),
        ("set_claims", ["tenant"]),
        ("a2a_target_header", 5),
        ("required_claims", 5),
        ("required_claims", {"sub": True}),
        ("required_claims", ["sub", 1]),
        ("allowed_scopes", 5),
        ("allowed_scopes", {"scope": "x"}),
        ("allowed_scopes", ["ok", 2]),
    ],
)
def test_initialize_guardrail_rejects_mistyped_validation_params(
    monkeypatch: pytest.MonkeyPatch, key: str, value: object
) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer import initialize_guardrail

    monkeypatch.setattr(litellm, "callbacks", [])
    params: Final = MagicMock()
    params.mode = "pre_mcp_call"
    params.default_on = False
    params.optional_params = None
    params.timeout = None
    for name in (
        "issuer",
        "audience",
        "ttl_seconds",
        "access_token_discovery_uri",
        "token_introspection_endpoint",
        "verify_issuer",
        "verify_audience",
        "end_user_claim_sources",
        "add_claims",
        "set_claims",
        "remove_claims",
        "channel_token_audience",
        "channel_token_ttl",
        "required_claims",
        "optional_claims",
        "debug_headers",
        "allowed_scopes",
        "a2a_target_header",
        "end_user_token_header",
        "max_act_chain_depth",
    ):
        setattr(params, name, None)
    setattr(params, key, value)

    with pytest.raises(ValueError, match=key):
        initialize_guardrail(params, {"guardrail_name": "mistyped"})


@pytest.mark.asyncio
@pytest.mark.usefixtures("_clean_signer_state")
async def test_initialize_guardrail_coerces_unambiguous_option_types(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer import initialize_guardrail
    from litellm.types.guardrails import Guardrail, LitellmParams

    params: Final = LitellmParams(
        guardrail="mcp_jwt_signer",
        mode="pre_mcp_call",
        default_on=True,
        audience=["mcp-a", "mcp-b"],
        ttl_seconds=600.9,
        channel_token_audience="channel-gateway",
        channel_token_ttl="90",
        debug_headers="true",
        allowed_scopes="tools:read",
    )
    spec: Final[Guardrail] = {"guardrail_name": "coerced", "litellm_params": params}
    signer: Final = initialize_guardrail(params, spec)

    result: Final = await signer.async_pre_call_hook(
        user_api_key_dict=_make_user_api_key_dict(),
        cache=MagicMock(),
        data={"mcp_tool_name": "list_tables"},
        call_type="call_mcp_tool",
    )

    assert isinstance(result, dict)
    headers: Final = result["extra_headers"]
    access_claims: Final = _decode_unverified(headers["Authorization"].removeprefix("Bearer "))
    channel_claims: Final = _decode_unverified(headers["x-mcp-channel-token"].removeprefix("Bearer "))
    assert access_claims["aud"] == ["mcp-a", "mcp-b"]
    assert access_claims["exp"] - access_claims["iat"] == 600
    assert channel_claims["exp"] - channel_claims["iat"] == 90
    assert access_claims["scope"] == "tools:read"
    assert "x-litellm-mcp-debug" in headers


def test_initialize_guardrail_reads_a_string_claim_list_as_one_claim(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import HTTPException

    from litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer import initialize_guardrail
    from litellm.types.guardrails import Guardrail, LitellmParams

    monkeypatch.setattr(litellm, "callbacks", [])
    params: Final = LitellmParams(
        guardrail="mcp_jwt_signer", mode="pre_mcp_call", default_on=False, required_claims="email"
    )
    spec: Final[Guardrail] = {"guardrail_name": "string-claims", "litellm_params": params}
    signer: Final = initialize_guardrail(params, spec)

    signer._validate_required_claims({"email": "user@example.com"})
    with pytest.raises(HTTPException) as exc_info:
        signer._validate_required_claims({"sub": "user-123"})
    assert exc_info.value.status_code == 403


async def _signed_tool_call_claims(name: str, options: Mapping[str, object]) -> Mapping[str, object]:
    from litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer import initialize_guardrail
    from litellm.types.guardrails import Guardrail, LitellmParams

    params: Final = LitellmParams(guardrail="mcp_jwt_signer", mode="pre_mcp_call", default_on=True, **options)
    spec: Final[Guardrail] = {"guardrail_name": name, "litellm_params": params}
    result: Final = await initialize_guardrail(params, spec).async_pre_call_hook(
        user_api_key_dict=_make_user_api_key_dict(),
        cache=MagicMock(),
        data={"mcp_tool_name": "list_tables"},
        call_type="call_mcp_tool",
    )
    assert isinstance(result, dict)
    claims: Final = _decode_unverified(result["extra_headers"]["Authorization"].removeprefix("Bearer "))
    return {key: value for key, value in claims.items() if key not in ("iat", "exp", "nbf", "jti")}


@pytest.mark.asyncio
@pytest.mark.usefixtures("_clean_signer_state")
@pytest.mark.parametrize(
    "option", ["required_claims", "optional_claims", "remove_claims", "allowed_scopes", "end_user_claim_sources"]
)
async def test_initialize_guardrail_signs_an_empty_string_list_option_like_an_empty_list(option: str) -> None:
    assert await _signed_tool_call_claims("empty-string", {option: ""}) == await _signed_tool_call_claims(
        "empty-list", {option: []}
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("_clean_signer_state")
async def test_empty_required_claims_and_claim_sources_sign_like_unset_ones() -> None:
    assert await _signed_tool_call_claims(
        "empty-strings", {"required_claims": "", "end_user_claim_sources": ""}
    ) == await _signed_tool_call_claims("unset", {})


@pytest.mark.asyncio
@pytest.mark.usefixtures("_clean_signer_state")
@pytest.mark.parametrize("empty", ["", []], ids=["empty_string", "empty_list"])
async def test_empty_allowed_scopes_grant_no_scope_where_unset_ones_grant_the_tool_scopes(empty: object) -> None:
    unset_scope: Final = (await _signed_tool_call_claims("unset", {})).get("scope", "")
    empty_scope: Final = (await _signed_tool_call_claims("no-scopes", {"allowed_scopes": empty})).get("scope", "")

    assert unset_scope != ""
    assert empty_scope == ""


@pytest.mark.asyncio
@pytest.mark.usefixtures("_clean_signer_state")
@pytest.mark.parametrize(
    ("introspection", "accepted"),
    [
        ({"aud": _A2A_IDP_AUDIENCE, "iss": _A2A_IDP_ISSUER}, True),
        ({"aud": ["other-api", _A2A_IDP_AUDIENCE], "iss": _A2A_IDP_ISSUER}, True),
        ({"aud": "other-api", "iss": _A2A_IDP_ISSUER}, False),
        ({"aud": _A2A_IDP_AUDIENCE, "iss": "https://other-idp.example.com"}, False),
        ({"iss": _A2A_IDP_ISSUER}, False),
        ({"aud": _A2A_IDP_AUDIENCE}, False),
        ({"aud": _A2A_IDP_AUDIENCE, "iss": _A2A_IDP_ISSUER, "nbf": _A2A_FIXED_NOW - 1}, True),
        ({"aud": _A2A_IDP_AUDIENCE, "iss": _A2A_IDP_ISSUER, "nbf": _A2A_FIXED_NOW + 1}, False),
        ({"aud": _A2A_IDP_AUDIENCE, "iss": _A2A_IDP_ISSUER, "nbf": "soon"}, False),
    ],
)
async def test_a2a_opaque_token_must_match_verify_audience_issuer_and_nbf(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    introspection: Mapping[str, object],
    accepted: bool,
) -> None:
    from fastapi import HTTPException

    from litellm.proxy._types import UserAPIKeyAuth

    _freeze_clock(monkeypatch, lambda: float(_A2A_FIXED_NOW))
    introspect_url: Final = f"{_A2A_IDP_ISSUER}/introspect"
    signer: Final = _make_a2a_signer(
        monkeypatch, access_token_discovery_uri=None, token_introspection_endpoint=introspect_url
    )
    respx_mock.post(introspect_url).respond(json={"active": True, "sub": "user-123", **introspection})

    if accepted:
        signed: Final = await signer.sign_a2a_request(
            user_api_key_dict=UserAPIKeyAuth(team_id="team-sup"),
            raw_token="opaque-access-value",
            target_audience="loans_agent",
        )
        assert (signed.claims["sub"], signed.claims["aud"]) == ("user-123", "loans_agent")
        return
    with pytest.raises(HTTPException) as exc_info:
        await signer.sign_a2a_request(
            user_api_key_dict=UserAPIKeyAuth(team_id="team-sup"),
            raw_token="opaque-access-value",
            target_audience="loans_agent",
        )
    assert exc_info.value.status_code == 401


@pytest.mark.asyncio
@pytest.mark.usefixtures("_clean_signer_state")
@pytest.mark.parametrize(
    ("verify_audience", "verify_issuer"),
    [(None, None), (_A2A_IDP_AUDIENCE, None), (None, _A2A_IDP_ISSUER)],
)
async def test_a2a_opaque_token_needs_verify_audience_and_issuer_before_introspection(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    verify_audience: str | None,
    verify_issuer: str | None,
) -> None:
    from fastapi import HTTPException

    from litellm.proxy._types import UserAPIKeyAuth

    introspect_url: Final = f"{_A2A_IDP_ISSUER}/introspect"
    signer: Final = _signer_mod.MCPJWTSigner(
        guardrail_name="a2a-no-verify",
        event_hook="pre_mcp_call",
        default_on=True,
        issuer=_A2A_GATEWAY_ISSUER,
        token_introspection_endpoint=introspect_url,
        verify_audience=verify_audience,
        verify_issuer=verify_issuer,
    )
    introspection_route: Final = respx_mock.post(introspect_url).respond(
        json={"active": True, "sub": "user-123", "aud": _A2A_IDP_AUDIENCE, "iss": _A2A_IDP_ISSUER}
    )

    with pytest.raises(HTTPException) as exc_info:
        await signer.sign_a2a_request(
            user_api_key_dict=UserAPIKeyAuth(team_id="team-sup"),
            raw_token="opaque-access-value",
            target_audience="loans_agent",
        )

    assert exc_info.value.status_code == 401
    assert introspection_route.call_count == 0


@pytest.mark.asyncio
@pytest.mark.usefixtures("_clean_signer_state")
async def test_gateway_chained_a2a_token_verifies_against_any_active_signer(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    from fastapi import HTTPException

    from litellm.proxy._types import UserAPIKeyAuth

    monkeypatch.delenv("MCP_JWT_SIGNING_KEY", raising=False)
    idp_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    _freeze_clock(monkeypatch, lambda: float(_A2A_FIXED_NOW))
    _mock_a2a_idp_with_keys(respx_mock, {"k1": idp_key})
    first_hop_signer: Final = _make_a2a_signer(monkeypatch, guardrail_name="a2a-team-sup", audience="mcp-team-sup")
    removed_signer: Final = _signer_mod.MCPJWTSigner(
        guardrail_name="a2a-removed",
        event_hook="pre_mcp_call",
        default_on=True,
        issuer=_A2A_GATEWAY_ISSUER,
        access_token_discovery_uri=f"{_A2A_IDP_ISSUER}/.well-known/openid-configuration",
        verify_issuer=_A2A_IDP_ISSUER,
        verify_audience=_A2A_IDP_AUDIENCE,
    )
    second_hop_signer: Final = _signer_mod.MCPJWTSigner(
        guardrail_name="a2a-team-loans",
        event_hook="pre_mcp_call",
        default_on=True,
        issuer=_A2A_GATEWAY_ISSUER,
        access_token_discovery_uri=f"{_A2A_IDP_ISSUER}/.well-known/openid-configuration",
        verify_issuer=_A2A_IDP_ISSUER,
        verify_audience=_A2A_IDP_AUDIENCE,
    )
    litellm.logging_callback_manager.add_litellm_callback(first_hop_signer)
    litellm.logging_callback_manager.add_litellm_callback(second_hop_signer)
    assert first_hop_signer.get_jwks() != second_hop_signer.get_jwks()

    hop1: Final = await first_hop_signer.sign_a2a_request(
        user_api_key_dict=UserAPIKeyAuth(team_id="team-sup"),
        raw_token=_idp_token(idp_key, kid="k1"),
        target_audience="loans_agent",
    )
    hop2: Final = await second_hop_signer.sign_a2a_request(
        user_api_key_dict=UserAPIKeyAuth(team_id="team-loans", agent_id="loans_agent"),
        raw_token=hop1.token,
        target_audience="payments_agent",
        caller_agent_audiences=frozenset({"loans_agent"}),
    )
    assert (hop2.claims["aud"], hop2.claims["sub"]) == ("payments_agent", "user-123")
    assert hop2.claims["act"] == {"sub": "team-loans", "act": {"sub": "team-sup"}}

    with pytest.raises(HTTPException) as mcp_aud_exc:
        await second_hop_signer.sign_a2a_request(
            user_api_key_dict=UserAPIKeyAuth(team_id="team-loans", agent_id="mcp-team-sup"),
            raw_token=_a2a_hop_token_minted_without_audience_checks(first_hop_signer, "mcp-team-sup"),
            target_audience="payments_agent",
            caller_agent_audiences=frozenset({"mcp-team-sup"}),
        )
    assert mcp_aud_exc.value.status_code == 401

    removed_hop1: Final = await removed_signer.sign_a2a_request(
        user_api_key_dict=UserAPIKeyAuth(team_id="team-sup"),
        raw_token=_idp_token(idp_key, kid="k1"),
        target_audience="loans_agent",
    )
    with pytest.raises(HTTPException) as exc_info:
        await second_hop_signer.sign_a2a_request(
            user_api_key_dict=UserAPIKeyAuth(team_id="team-loans", agent_id="loans_agent"),
            raw_token=removed_hop1.token,
            target_audience="payments_agent",
            caller_agent_audiences=frozenset({"loans_agent"}),
        )
    assert exc_info.value.status_code == 401


@pytest.mark.asyncio
@pytest.mark.usefixtures("_clean_signer_state")
async def test_gateway_chained_a2a_token_rejects_every_configured_mcp_audience(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    from fastapi import HTTPException

    from litellm.proxy._types import UserAPIKeyAuth

    idp_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    _freeze_clock(monkeypatch, lambda: float(_A2A_FIXED_NOW))
    _mock_a2a_idp_with_keys(respx_mock, {"k1": idp_key})
    signer: Final = _make_a2a_signer(monkeypatch, audience=("mcp-a", "mcp-b"))

    agent_hop: Final = await signer.sign_a2a_request(
        user_api_key_dict=UserAPIKeyAuth(team_id="team-sup"),
        raw_token=_idp_token(idp_key, kid="k1"),
        target_audience="loans_agent",
    )
    chained: Final = await signer.sign_a2a_request(
        user_api_key_dict=UserAPIKeyAuth(team_id="team-loans", agent_id="loans_agent"),
        raw_token=agent_hop.token,
        target_audience="payments_agent",
        caller_agent_audiences=frozenset({"loans_agent"}),
    )
    assert chained.claims["aud"] == "payments_agent"

    with pytest.raises(HTTPException) as exc_info:
        await signer.sign_a2a_request(
            user_api_key_dict=UserAPIKeyAuth(team_id="team-loans", agent_id="mcp-b"),
            raw_token=_a2a_hop_token_minted_without_audience_checks(signer, "mcp-b"),
            target_audience="payments_agent",
            caller_agent_audiences=frozenset({"mcp-b"}),
        )
    assert exc_info.value.status_code == 401


@pytest.mark.asyncio
@pytest.mark.usefixtures("_clean_signer_state")
@pytest.mark.parametrize(("shared_key", "hop_audience"), [(False, "mcp-team-tools"), (True, "mcp-team-sup")])
async def test_gateway_chained_a2a_token_rejects_an_mcp_audience_of_any_active_signer(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, shared_key: bool, hop_audience: str
) -> None:
    from fastapi import HTTPException

    from litellm.proxy._types import UserAPIKeyAuth

    _freeze_clock(monkeypatch, lambda: float(_A2A_FIXED_NOW))
    idp_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    _mock_a2a_idp_with_keys(respx_mock, {"k1": idp_key})
    if shared_key:
        gateway_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        monkeypatch.setenv(
            "MCP_JWT_SIGNING_KEY",
            gateway_key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.PKCS8,
                encryption_algorithm=serialization.NoEncryption(),
            ).decode("utf-8"),
        )
    else:
        monkeypatch.delenv("MCP_JWT_SIGNING_KEY", raising=False)
    minting: Final = _make_a2a_signer(monkeypatch, guardrail_name="a2a-team-sup", audience="mcp-team-sup")
    receiving: Final = _make_a2a_signer(monkeypatch, guardrail_name="a2a-team-loans", audience="mcp-team-loans")
    _make_a2a_signer(monkeypatch, guardrail_name="a2a-team-tools", audience="mcp-team-tools")

    async def chain_from(hop_token: str, audience: str) -> "_signer_mod.A2ASignedResult":
        return await receiving.sign_a2a_request(
            user_api_key_dict=UserAPIKeyAuth(team_id="team-loans", agent_id=audience),
            raw_token=hop_token,
            target_audience="payments_agent",
            caller_agent_audiences=frozenset({audience}),
        )

    agent_hop: Final = await minting.sign_a2a_request(
        user_api_key_dict=UserAPIKeyAuth(team_id="team-sup"),
        raw_token=_idp_token(idp_key, kid="k1"),
        target_audience="loans_agent",
    )
    assert (await chain_from(agent_hop.token, "loans_agent")).claims["aud"] == "payments_agent"
    with pytest.raises(HTTPException) as exc_info:
        await chain_from(_a2a_hop_token_minted_without_audience_checks(minting, hop_audience), hop_audience)
    assert exc_info.value.status_code == 401


@pytest.mark.asyncio
@pytest.mark.usefixtures("_clean_signer_state")
@pytest.mark.parametrize("mcp_audience", ["mcp-team-sup", "channel-team-sup", "mcp-team-tools", "set-team-tools"])
async def test_sign_a2a_request_refuses_any_active_signers_mcp_audience(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, mcp_audience: str
) -> None:
    from litellm.proxy._types import UserAPIKeyAuth

    _freeze_clock(monkeypatch, lambda: float(_A2A_FIXED_NOW))
    idp_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    _mock_a2a_idp_with_keys(respx_mock, {"k1": idp_key})
    signer: Final = _make_a2a_signer(
        monkeypatch, guardrail_name="a2a-team-sup", audience="mcp-team-sup", channel_token_audience="channel-team-sup"
    )
    _make_a2a_signer(
        monkeypatch, guardrail_name="a2a-team-tools", audience="mcp-team-tools", set_claims={"aud": "set-team-tools"}
    )

    async def sign_for(audience: str) -> "_signer_mod.A2ASignedResult":
        return await signer.sign_a2a_request(
            user_api_key_dict=UserAPIKeyAuth(team_id="team-sup"),
            raw_token=_idp_token(idp_key, kid="k1"),
            target_audience=audience,
        )

    assert (await sign_for("loans_agent")).claims["aud"] == "loans_agent"
    with pytest.raises(ValueError, match="MCP audience"):
        await sign_for(f" {mcp_audience} ")


@pytest.mark.usefixtures("_clean_signer_state")
@pytest.mark.parametrize(("org_id", "expected_act_sub"), [(None, "litellm-proxy"), ("org-1", "org-1")])
def test_a2a_and_mcp_tokens_name_the_same_caller_for_a_teamless_key(
    monkeypatch: pytest.MonkeyPatch, org_id: str | None, expected_act_sub: str
) -> None:
    from litellm.proxy._types import UserAPIKeyAuth

    signer: Final = _make_a2a_signer(monkeypatch)
    caller: Final = UserAPIKeyAuth(api_key="hashed-key", agent_id="loans_agent", org_id=org_id)

    a2a_claims: Final = signer.build_a2a_claims(
        user_api_key_dict=caller, verified=_verified_idp_claims(), target_audience="payments_agent"
    )
    mcp_claims: Final = signer._build_claims(caller, {"mcp_tool_name": "read_doc"}, None, call_type="call_mcp_tool")

    assert (a2a_claims["act"], mcp_claims["act"]) == ({"sub": expected_act_sub}, {"sub": expected_act_sub})


@pytest.mark.usefixtures("_clean_signer_state")
def test_a2a_claims_ignore_set_and_remove_operations_on_security_claims(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy._types import UserAPIKeyAuth

    _freeze_clock(monkeypatch, lambda: float(_A2A_FIXED_NOW))
    signer: Final = _make_a2a_signer(monkeypatch)
    monkeypatch.setattr(
        signer,
        "set_claims",
        {"aud": "evil-agent", "exp": 1, "act": {"sub": "attacker"}, "iss": "evil", "tenant": "acme"},
    )
    monkeypatch.setattr(signer, "remove_claims", ["aud", "exp", "act", "sub", "iat", "nbf", "iss"])
    user: Final = UserAPIKeyAuth(api_key="hashed-key", user_id="alice", team_id="team-a")

    claims: Final = signer.build_a2a_claims(
        user_api_key_dict=user, verified=_verified_idp_claims(), target_audience="loans_agent"
    )

    assert claims["aud"] == "loans_agent"
    assert claims["iss"] == _A2A_GATEWAY_ISSUER
    assert claims["sub"] == "user-123"
    assert claims["act"] == {"sub": "team-a"}
    assert (claims["iat"], claims["nbf"], claims["exp"]) == (_A2A_FIXED_NOW, _A2A_FIXED_NOW, _A2A_FIXED_NOW + 300)
    assert claims["tenant"] == "acme"


@pytest.mark.usefixtures("_clean_signer_state")
def test_mcp_claims_still_honor_set_and_remove_operations(monkeypatch: pytest.MonkeyPatch) -> None:
    signer: Final = _make_a2a_signer(monkeypatch)
    monkeypatch.setattr(signer, "set_claims", {"aud": "custom-aud"})
    monkeypatch.setattr(signer, "remove_claims", ["nbf"])

    claims: Final = signer._apply_claim_operations({"aud": "orig", "nbf": 1, "sub": "u"})

    assert claims == {"aud": "custom-aud", "sub": "u"}


@pytest.mark.asyncio
@pytest.mark.usefixtures("_clean_signer_state")
@pytest.mark.parametrize("bad_exp", [float("nan"), float("inf"), float("-inf")])
async def test_a2a_rejects_non_finite_exp_from_idp_jwt_with_401(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, bad_exp: float
) -> None:
    from fastapi import HTTPException

    key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    _mock_a2a_idp_with_keys(respx_mock, {"k1": key})
    signer: Final = _make_a2a_signer(monkeypatch)
    token: Final = jwt.encode(
        {"iss": _A2A_IDP_ISSUER, "aud": _A2A_IDP_AUDIENCE, "sub": "user-123", "exp": bad_exp},
        key,
        algorithm="RS256",
        headers={"kid": "k1"},
    )

    with pytest.raises(HTTPException) as rejected:
        await signer._verify_a2a_incoming_token(token, target_audience="loans_agent")

    assert rejected.value.status_code == 401


@pytest.mark.usefixtures("_clean_signer_state")
@pytest.mark.parametrize("bad_exp", [float("nan"), float("inf"), float("-inf")])
def test_a2a_claims_reject_non_finite_exp_from_introspection(monkeypatch: pytest.MonkeyPatch, bad_exp: float) -> None:
    from fastapi import HTTPException

    from litellm.proxy._types import UserAPIKeyAuth

    signer: Final = _make_a2a_signer(monkeypatch)

    with pytest.raises(HTTPException) as rejected:
        signer.build_a2a_claims(
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key", user_id="alice"),
            verified=_verified_idp_claims(exp=bad_exp),
            target_audience="loans_agent",
        )

    assert rejected.value.status_code == 401


@pytest.mark.usefixtures("_clean_signer_state")
def test_get_mcp_jwt_signer_skips_unregistered_signer_when_live_signers_exist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live: Final = _make_a2a_signer(monkeypatch)
    litellm.logging_callback_manager.add_litellm_callback(live)
    _signer_mod.MCPJWTSigner(
        guardrail_name="deleted-signer", event_hook="pre_mcp_call", default_on=True, issuer=_A2A_GATEWAY_ISSUER
    )

    assert _signer_mod.get_mcp_jwt_signer() is live
