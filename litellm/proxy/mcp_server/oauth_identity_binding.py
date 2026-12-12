"""Per-user OAuth identity binding: verify the upstream OIDC principal matches the LiteLLM caller.

Closes the confused-deputy gap where a browser authenticated upstream as one principal produces a
token that the relay stores under a different, LiteLLM-authenticated principal: before the token
endpoint returns, stores, or caches an exchanged token for an identity-bound server, the id_token
is validated (signature via the pinned issuer's JWKS, issuer, audience, expiry) and its principal
claim is compared to the caller's trusted LiteLLM identity. Mismatches fail closed in enforce mode
and are logged in audit mode.
"""

import hashlib
import hmac
import json
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal, Protocol, TypeAlias

import jwt
from fastapi import HTTPException
from jwt.types import Options
from pydantic import TypeAdapter
from typing_extensions import assert_never

from litellm._logging import verbose_logger
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
from litellm.types.llms.custom_http import httpxSpecialProvider
from litellm.types.mcp_server.mcp_server_manager import MCPOAuthIdentityBinding, MCPServer

_ALLOWED_ID_TOKEN_ALGORITHMS: Final = (
    "RS256",
    "RS384",
    "RS512",
    "ES256",
    "ES384",
    "ES512",
    "PS256",
    "PS384",
    "PS512",
)
_JWKS_CACHE_TTL_SECONDS: Final = 3600
_DECODED_JSON: Final = TypeAdapter(object)
_jwks_cache: Final = InMemoryCache(default_ttl=_JWKS_CACHE_TTL_SECONDS)

JwksFetcher: TypeAlias = Callable[
    [MCPOAuthIdentityBinding],
    Awaitable[Sequence[Mapping[str, object]]],
]
CallerPrincipalLoader: TypeAlias = Callable[
    [str, MCPOAuthIdentityBinding],
    Awaitable[str | None],
]


@dataclass(frozen=True, slots=True)
class VerifiedRefreshToken:
    refresh_token: str
    binding_proof: str


StoredRefreshTokenLoader: TypeAlias = Callable[
    [str, str, MCPOAuthIdentityBinding],
    Awaitable[VerifiedRefreshToken | None],
]

_RejectionCode: TypeAlias = Literal["oauth_principal_mismatch", "oauth_identity_binding_failed"]


@dataclass(frozen=True, slots=True)
class _BindingRejection:
    code: _RejectionCode
    description: str


@dataclass(frozen=True, slots=True)
class RefreshOwnershipProven:
    """The gateway itself unwrapped the upstream refresh token from a sealed per-user envelope."""


@dataclass(frozen=True, slots=True)
class RefreshTokenPresented:
    refresh_token: str


RefreshOwnership: TypeAlias = RefreshOwnershipProven | RefreshTokenPresented | None


class BindingValidator(Protocol):
    async def __call__(
        self,
        *,
        server: MCPServer,
        token_response: Mapping[str, object],
        litellm_user_id: str | None,
        grant_type: str,
        refresh_ownership: RefreshOwnership,
    ) -> str | None: ...


async def _fetch_issuer_jwks(binding: MCPOAuthIdentityBinding) -> Sequence[Mapping[str, object]]:
    if binding.jwks is not None:
        return binding.jwks["keys"]
    jwks_url: Final[str] = binding.jwks_url or await _discover_jwks_url(binding.issuer)
    cached: Final = await _jwks_cache.async_get_cache(jwks_url)
    if isinstance(cached, list):
        return cached
    client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.Oauth2Check)
    response: Final = await client.get(jwks_url)
    response.raise_for_status()
    document: Final = _DECODED_JSON.validate_python(response.json())
    keys: Final = document.get("keys") if isinstance(document, dict) else None
    if not isinstance(keys, list):
        raise TypeError(f"JWKS document at {jwks_url} has no 'keys' array")
    await _jwks_cache.async_set_cache(jwks_url, keys, ttl=_JWKS_CACHE_TTL_SECONDS)
    return keys


async def _discover_jwks_url(issuer: str) -> str:
    discovery_url: Final = f"{issuer.rstrip('/')}/.well-known/openid-configuration"
    client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.Oauth2Check)
    response: Final = await client.get(discovery_url)
    response.raise_for_status()
    metadata: Final = _DECODED_JSON.validate_python(response.json())
    jwks_uri: Final = metadata.get("jwks_uri") if isinstance(metadata, dict) else None
    if not isinstance(jwks_uri, str) or not jwks_uri:
        raise ValueError(f"OIDC discovery at {discovery_url} returned no jwks_uri")
    return jwks_uri


def _kid(key: Mapping[str, object]) -> object:
    return key.get("kid") if isinstance(key, Mapping) else None  # pyright: ignore[reportUnnecessaryIsInstance]  # a served JWKS can hold null or a string


def _loadable_keys(keys: Sequence[Mapping[str, object]]) -> "Iterator[jwt.PyJWK]":
    for key in keys:
        try:
            yield jwt.PyJWK(dict(key))
        except Exception as exc:  # noqa: BLE001  # a key PyJWT cannot load verifies no token, so it is not a match
            verbose_logger.warning(
                "oauth_identity_binding: skipped unloadable signing key kid=%r (%s)", _kid(key), type(exc).__name__
            )


def _select_signing_keys(
    id_token: str, keys: Sequence[Mapping[str, object]]
) -> "tuple[jwt.PyJWK, ...] | _BindingRejection":
    header: Final = jwt.get_unverified_header(id_token)
    kid: Final = header.get("kid")
    candidates: Final = tuple(keys[:1]) if kid is None else tuple(key for key in keys if _kid(key) == kid)
    if not candidates:
        return _BindingRejection(
            code="oauth_identity_binding_failed",
            description=f"id_token signing key (kid={kid!r}) not found in the issuer's JWKS",
        )
    return tuple(_loadable_keys(candidates)) or _BindingRejection(
        code="oauth_identity_binding_failed",
        description="invalid id_token header or issuer signing key",
    )


def _decode_id_token(
    id_token: str,
    binding: MCPOAuthIdentityBinding,
    signing_keys: "Sequence[jwt.PyJWK]",
) -> "Mapping[str, object] | _BindingRejection":
    decode_options: Final[Options] = {"require": ("iss", "exp", "aud", "sub", "iat")}
    for signing_key in signing_keys:
        try:
            return jwt.decode(
                id_token,
                signing_key.key,
                algorithms=_ALLOWED_ID_TOKEN_ALGORITHMS,
                issuer=binding.issuer,
                audience=binding.audiences,
                options=decode_options,
            )
        except jwt.InvalidSignatureError:
            continue
        except jwt.InvalidTokenError as exc:
            return _BindingRejection(
                code="oauth_identity_binding_failed",
                description=f"id_token validation failed: {exc}",
            )
        except Exception as exc:  # noqa: BLE001  # a key that cannot check this token is not a match, never a 500
            verbose_logger.warning(
                "oauth_identity_binding: skipped signing key kid=%r that cannot verify the id_token (%s)",
                signing_key.key_id,
                type(exc).__name__,
            )
    return _BindingRejection(
        code="oauth_identity_binding_failed",
        description="id_token validation failed: Signature verification failed",
    )


def _upstream_principal(
    claims: Mapping[str, object],
    binding: MCPOAuthIdentityBinding,
) -> "str | _BindingRejection":
    principal: Final = claims.get(binding.principal_claim)
    if not isinstance(principal, str) or not principal:
        return _BindingRejection(
            code="oauth_identity_binding_failed",
            description=f"id_token has no usable '{binding.principal_claim}' claim",
        )
    if (
        binding.principal_claim == "email"
        and binding.require_email_verified
        and claims.get("email_verified") is not True
    ):
        return _BindingRejection(
            code="oauth_identity_binding_failed",
            description="id_token email is not verified (email_verified is not true)",
        )
    return principal


async def _load_caller_principal(litellm_user_id: str, binding: MCPOAuthIdentityBinding) -> str | None:
    if binding.caller_field == "user_id":
        return litellm_user_id
    from litellm.proxy.mcp_server.bridge_token_flow import (  # noqa: PLC0415  # inline import avoids a module-load circular import
        load_active_user_by_id,
    )

    loaded: Final = await load_active_user_by_id(litellm_user_id)
    if isinstance(loaded, str):
        return None
    return loaded.user_email


async def _load_stored_refresh_token(
    litellm_user_id: str, server_id: str, binding: MCPOAuthIdentityBinding
) -> VerifiedRefreshToken | None:
    try:
        from litellm.proxy.mcp_server.db import (  # noqa: PLC0415  # keep database imports lazy
            get_user_oauth_credential,
        )
        from litellm.proxy.utils import get_prisma_client_or_throw  # noqa: PLC0415  # keep database imports lazy

        prisma_client: Final = get_prisma_client_or_throw(
            "Database not connected. Cannot verify OAuth refresh token ownership."
        )
        cred: Final = await get_user_oauth_credential(
            prisma_client=prisma_client,
            user_id=litellm_user_id,
            server_id=server_id,
            include_invalidated=True,
        )
        if not cred or not await credential_binding_matches(binding, litellm_user_id, server_id, cred):
            return None
        refresh_token: Final = cred.get("refresh_token")
        proof: Final = cred.get("identity_binding_proof")
        return VerifiedRefreshToken(refresh_token, proof) if refresh_token and proof else None
    except Exception:  # noqa: BLE001  # a credential lookup failure must fail closed
        return None


async def current_binding_proof(
    binding: MCPOAuthIdentityBinding,
    user_id: str,
    server_id: str,
    caller_principal_loader: CallerPrincipalLoader = _load_caller_principal,
) -> str | None:
    principal: Final = await caller_principal_loader(user_id, binding)
    if not principal:
        return None
    return _binding_proof(binding, user_id, server_id, principal)


def _binding_proof(binding: MCPOAuthIdentityBinding, user_id: str, server_id: str, principal: str) -> str:
    payload: Final = json.dumps(
        ("oidc-nonce-v1", server_id, user_id, principal, binding.model_dump(mode="json", exclude={"jwks"})),
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


async def credential_binding_matches(
    binding: MCPOAuthIdentityBinding,
    user_id: str,
    server_id: str,
    credential: Mapping[str, object],
    caller_principal_loader: CallerPrincipalLoader = _load_caller_principal,
) -> bool:
    stored: Final = credential.get("identity_binding_proof")
    if not isinstance(stored, str) or not stored:
        return False
    expected: Final = await current_binding_proof(binding, user_id, server_id, caller_principal_loader)
    return expected is not None and hmac.compare_digest(stored, expected)


def _principals_match(upstream: str, caller: str, binding: MCPOAuthIdentityBinding) -> bool:
    if binding.principal_claim == "email" or binding.caller_field == "user_email":
        return upstream.strip().casefold() == caller.strip().casefold()
    return upstream == caller


async def _evaluate_refresh_ownership(
    binding: MCPOAuthIdentityBinding,
    litellm_user_id: str | None,
    server_id: str,
    refresh_ownership: RefreshOwnership,
    stored_refresh_token_loader: StoredRefreshTokenLoader,
) -> _BindingRejection | str:
    match refresh_ownership:
        case RefreshOwnershipProven():
            return _BindingRejection(
                code="oauth_identity_binding_failed",
                description="an identity envelope alone does not prove upstream principal binding",
            )
        case None:
            return _BindingRejection(
                code="oauth_identity_binding_failed",
                description="refresh_token grant without an id_token carries no refresh token to prove ownership of",
            )
        case RefreshTokenPresented(refresh_token):
            if not litellm_user_id:
                return _BindingRejection(
                    code="oauth_identity_binding_failed",
                    description="the request carries no resolvable LiteLLM user identity to bind the credential to",
                )
            stored: Final = await stored_refresh_token_loader(litellm_user_id, server_id, binding)
            if stored is None or not hmac.compare_digest(stored.refresh_token, refresh_token):
                return _BindingRejection(
                    code="oauth_identity_binding_failed",
                    description="the presented refresh_token is not the caller's stored credential for this server",
                )
            return stored.binding_proof
    assert_never(refresh_ownership)  # pragma: no cover


async def _evaluate_binding(
    binding: MCPOAuthIdentityBinding,
    token_response: Mapping[str, object],
    litellm_user_id: str | None,
    grant_type: str,
    server_id: str,
    refresh_ownership: RefreshOwnership,
    jwks_fetcher: JwksFetcher,
    caller_principal_loader: CallerPrincipalLoader,
    stored_refresh_token_loader: StoredRefreshTokenLoader,
    expected_nonce: str | None,
) -> _BindingRejection | str:
    id_token: Final = token_response.get("id_token")
    if not isinstance(id_token, str) or not id_token:
        if grant_type != "refresh_token":
            return _BindingRejection(
                code="oauth_identity_binding_failed",
                description="the upstream token response carries no id_token to bind the credential to a principal",
            )
        return await _evaluate_refresh_ownership(
            binding,
            litellm_user_id,
            server_id,
            refresh_ownership,
            stored_refresh_token_loader,
        )
    if not litellm_user_id:
        return _BindingRejection(
            code="oauth_identity_binding_failed",
            description="the request carries no resolvable LiteLLM user identity to bind the credential to",
        )
    try:
        keys: Final = await jwks_fetcher(binding)
    except Exception as exc:  # noqa: BLE001  # a JWKS fetch failure must fail closed, not surface as a 500
        return _BindingRejection(
            code="oauth_identity_binding_failed",
            description=f"could not fetch the issuer's JWKS: {exc}",
        )
    try:
        signing_keys: Final = _select_signing_keys(id_token, keys)
    except (jwt.PyJWTError, ValueError, TypeError):
        return _BindingRejection(
            code="oauth_identity_binding_failed",
            description="invalid id_token header or issuer signing key",
        )
    if isinstance(signing_keys, _BindingRejection):
        return signing_keys
    claims: Final = _decode_id_token(id_token, binding, signing_keys)
    if isinstance(claims, _BindingRejection):
        return claims
    if grant_type == "authorization_code" and (binding.mode == "enforce" or expected_nonce is not None):
        nonce: Final = claims.get("nonce")
        if not expected_nonce or not isinstance(nonce, str) or not hmac.compare_digest(nonce, expected_nonce):
            return _BindingRejection(
                code="oauth_identity_binding_failed",
                description="id_token nonce does not match the authenticated authorization transaction",
            )
    upstream: Final = _upstream_principal(claims, binding)
    if isinstance(upstream, _BindingRejection):
        return upstream
    caller: Final = await caller_principal_loader(litellm_user_id, binding)
    if not caller:
        return _BindingRejection(
            code="oauth_identity_binding_failed",
            description=f"the LiteLLM user has no '{binding.caller_field}' to compare the upstream principal against",
        )
    if not _principals_match(upstream, caller, binding):
        return _BindingRejection(
            code="oauth_principal_mismatch",
            description="The browser account does not match the selected credential owner.",
        )
    return _binding_proof(binding, litellm_user_id, server_id, caller)


async def enforce_oauth_identity_binding(
    server: MCPServer,
    token_response: Mapping[str, object],
    litellm_user_id: str | None,
    grant_type: str,
    refresh_ownership: RefreshOwnership,
    jwks_fetcher: JwksFetcher = _fetch_issuer_jwks,
    caller_principal_loader: CallerPrincipalLoader = _load_caller_principal,
    stored_refresh_token_loader: StoredRefreshTokenLoader = _load_stored_refresh_token,
    expected_nonce: str | None = None,
) -> str | None:
    """Validate the exchanged token's upstream principal against the LiteLLM caller.

    No-op when the server has no binding or it is disabled. In enforce mode a failure raises 403
    before the caller returns, stores, or caches the token; in audit mode failures are logged only.
    A refresh_token grant without an id_token is allowed only when the presented refresh token matches
    the caller's stored credential and that credential was previously identity-validated.
    """
    binding: Final = server.oauth_identity_binding
    if binding is None or binding.mode not in ("audit", "enforce"):
        return
    rejection: Final = await _evaluate_binding(
        binding=binding,
        token_response=token_response,
        litellm_user_id=litellm_user_id,
        grant_type=grant_type,
        server_id=server.server_id,
        refresh_ownership=refresh_ownership,
        jwks_fetcher=jwks_fetcher,
        caller_principal_loader=caller_principal_loader,
        stored_refresh_token_loader=stored_refresh_token_loader,
        expected_nonce=expected_nonce,
    )
    if isinstance(rejection, str):
        return rejection if binding.mode == "enforce" else None
    if binding.mode == "audit":
        verbose_logger.warning(
            "oauth_identity_binding audit: server=%s user=%s grant=%s rejected=%s (%s)",
            server.server_id,
            litellm_user_id,
            grant_type,
            rejection.code,
            rejection.description,
        )
        return
    raise HTTPException(
        status_code=403,
        detail={
            "error": rejection.code,
            "error_description": rejection.description,
            "server_id": server.server_id,
            "credential_owner": "caller",
            "credential_stored": False,
        },
    )
