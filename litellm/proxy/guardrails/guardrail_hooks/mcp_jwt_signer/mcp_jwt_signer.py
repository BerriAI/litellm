"""
MCPJWTSigner — Built-in LiteLLM guardrail for zero trust MCP authentication.

Signs outbound MCP requests with a LiteLLM-issued RS256 JWT so that MCP servers
can trust a single signing authority (liteLLM) instead of every upstream IdP.

Usage in config.yaml:

    guardrails:
      - guardrail_name: "mcp-jwt-signer"
        litellm_params:
          guardrail: mcp_jwt_signer
          mode: "pre_mcp_call"
          default_on: true

          # Core signing config
          issuer: "https://my-litellm.example.com"   # optional
          audience: "mcp"                             # optional
          ttl_seconds: 300                            # optional

          # FR-5: Verify + re-sign — validate incoming Bearer token before signing
          access_token_discovery_uri: "https://idp.example.com/.well-known/openid-configuration"
          token_introspection_endpoint: "https://idp.example.com/introspect"  # opaque tokens
          verify_issuer: "https://idp.example.com"   # expected iss in incoming JWT
          verify_audience: "api://my-app"             # expected aud in incoming JWT

          # FR-12: End-user identity mapping — ordered resolution chain
          # Supported: token:<claim>, litellm:user_id, litellm:email,
          #            litellm:end_user_id, litellm:team_id
          end_user_claim_sources:
            - "token:sub"
            - "token:email"
            - "litellm:user_id"

          # FR-13: Claim operations
          add_claims:             # add if key not already present in the JWT
            deployment_id: "prod-001"
          set_claims:             # always set (overrides computed value)
            env: "production"
          remove_claims:          # remove from final JWT
            - "nbf"

          # FR-14: Two-token model — issue a second JWT for the MCP transport channel
          channel_token_audience: "bedrock-gateway"
          channel_token_ttl: 60

          # FR-15: Incoming claim validation — enforce required IdP claims
          required_claims:
            - "sub"
            - "email"
          optional_claims:        # pass through from jwt_claims into outbound JWT
            - "groups"
            - "roles"

          # FR-9: Debug headers
          debug_headers: false    # emit x-litellm-mcp-debug header when true

          # FR-10: Configurable scopes — explicit list replaces auto-generation
          allowed_scopes:
            - "mcp:tools/call"
            - "mcp:tools/list"

MCP servers verify tokens via:
  GET /.well-known/openid-configuration  → { jwks_uri: ".../.well-known/jwks.json" }
  GET /.well-known/jwks.json             → RSA public key in JWKS format

Optionally set MCP_JWT_SIGNING_KEY env var (PEM string or file:///path) to use
your own RSA keypair. If unset, an RSA-2048 keypair is auto-generated at startup.
"""

import base64
import contextlib
import functools
import hashlib
import itertools
import math
import os
import re
import time
from collections.abc import AsyncIterator, Generator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Optional, TypeAlias

import httpx
import jwt
from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPrivateKey, RSAPublicKey
from fastapi import HTTPException
from pydantic import TypeAdapter
from typing_extensions import NotRequired, ReadOnly, TypedDict, Unpack

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.caching import DualCache
from litellm.constants import MCP_SPEND_LOG_MODEL_PREFIX
from litellm.integrations.custom_guardrail import (
    MCP_SERVER_GUARDRAILS_KEY,
    CustomGuardrail,
    log_guardrail_information,
)
from litellm.litellm_core_utils.core_helpers import as_str_mapping, decoded_json_object
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_utils.ai_tool_identity import is_system_tag
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.utils import CallTypesLiteral

if TYPE_CHECKING:
    from jwt.types import Options

_DECODED_JSON: Final = TypeAdapter(object)
_OBJECT_LIST_ADAPTER: Final = TypeAdapter(list[object])


class _CustomGuardrailOptions(TypedDict, total=False, extra_items=object):
    pass


class _OIDCDiscoveryDocument(TypedDict, total=False):
    jwks_uri: str


class _JWTDecodeKwargs(TypedDict):
    algorithms: Sequence[str]
    options: "Options"
    audience: NotRequired[str | Sequence[str]]
    issuer: NotRequired[str | Sequence[str]]


class _DebugHeaderClaims(TypedDict, total=False):
    sub: ReadOnly[object]
    iss: ReadOnly[object]
    exp: ReadOnly[object]
    scope: ReadOnly[str]


class _SignedClaimSummary(TypedDict):
    sub: ReadOnly[object]
    act: ReadOnly[Mapping[str, object]]
    exp: ReadOnly[object]


DEFAULT_A2A_TARGET_HEADER: Final = "x-end-user-jwt"
A2A_JWT_TYP: Final = "a2a+jwt"
DEFAULT_END_USER_TOKEN_HEADER: Final = "end-user-token"
DEFAULT_MAX_ACT_CHAIN_DEPTH: Final = 10

_RFC7230_HEADER_TOKEN_RE: Final = re.compile(r"\A[!#$%&'*+\-.^_`|~0-9A-Za-z]+\Z")
_FORBIDDEN_JWT_HEADERS: Final = frozenset(
    {
        "connection",
        "content-length",
        "content-type",
        "host",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)

_SigningPrivateKey: TypeAlias = RSAPrivateKey | Ed25519PrivateKey
_SigningPublicKey: TypeAlias = RSAPublicKey | Ed25519PublicKey


@dataclass(frozen=True, slots=True)
class _VerifiedIncomingToken:
    claims: Mapping[str, object]
    is_gateway_chain: bool


@dataclass(frozen=True, slots=True)
class A2ASignedResult:
    token: str
    claims: Mapping[str, object]
    headers: Mapping[str, str]
    target_header: str


_A2A_PROTECTED_CLAIMS: Final = ("iss", "sub", "aud", "exp", "iat", "nbf", "act")

_MCP_JWT_CALL_TYPES: Final = frozenset({"call_mcp_tool", "list_mcp_tools"})

# Simple in-memory JWKS cache: keyed by JWKS URI → (keys_list, fetched_at).
_jwks_cache: Final[dict[str, tuple[object, float]]] = {}
_JWKS_CACHE_TTL: Final = 3600  # 1 hour


def validate_jwt_header_name(name: str, *, allow_litellm_prefix: bool = False) -> str:
    """Validate an admin-configured HTTP header name against RFC 7230 token rules and reserved headers."""
    if not name or not _RFC7230_HEADER_TOKEN_RE.fullmatch(name):
        raise ValueError(f"Invalid HTTP header name: {name!r}")
    lowered: Final = name.lower()
    if lowered in _FORBIDDEN_JWT_HEADERS:
        raise ValueError(f"Header name {name!r} is a reserved hop-by-hop or framing header")
    if not allow_litellm_prefix and lowered.startswith("x-litellm-"):
        raise ValueError(f"Header name {name!r} uses the reserved 'x-litellm-' prefix")
    return name


def _validated_header_option(option: str, name: str) -> str:
    try:
        return validate_jwt_header_name(name)
    except ValueError as exc:
        raise ValueError(f"MCPJWTSigner: '{option}' is not a usable header name. {exc}") from exc


def _sanitize_act_chain(
    raw_act: object,
    *,
    max_depth: int,
) -> tuple[Mapping[str, object], int]:
    """Iteratively validate and copy an RFC 8693 act chain, retaining only 'sub' and nested 'act'."""
    if max_depth <= 0:
        raise ValueError("act chain depth exceeds maximum allowed depth")
    subjects: Final[list[str]] = []  # mutable-ok: iterative accumulator prevents recursion on untrusted JSON
    cursor: object = raw_act  # rebind-ok: advances iteratively across nested act mappings
    while True:
        if len(subjects) >= max_depth:
            raise ValueError(f"act chain depth exceeds max_depth={max_depth}")
        mapping = as_str_mapping(cursor)
        if mapping is None:
            raise ValueError("act claim must be a JSON object")
        raw_sub = mapping.get("sub")
        sub = raw_sub.strip() if isinstance(raw_sub, str) else ""
        if not sub:
            raise ValueError("act claim requires a non-empty string 'sub'")
        subjects.append(sub)
        if "act" not in mapping:
            break
        nested_act = mapping["act"]
        if nested_act is None:
            raise ValueError("nested act claim must be a JSON object")
        cursor = nested_act

    rebuilt: dict[str, object] | None = None  # mutable-ok: JSON-serializable nested act payload; # rebind-ok: fold
    for sub in reversed(subjects):
        rebuilt = {"sub": sub} if rebuilt is None else {"sub": sub, "act": rebuilt}
    if rebuilt is None:
        raise ValueError("act claim must be a JSON object")
    return rebuilt, len(subjects)


def _build_act_claim(
    current_act_sub: str,
    prior_act: object,
    *,
    max_depth: int = DEFAULT_MAX_ACT_CHAIN_DEPTH,
) -> Mapping[str, object]:
    """Build a nested RFC 8693 act claim enforcing total chain depth <= max_depth."""
    cleaned_sub: Final = current_act_sub.strip()
    if not cleaned_sub:
        raise ValueError("Actor subject must be a non-empty string")
    if max_depth < 1:
        raise ValueError(f"max_depth must be >= 1, got {max_depth}")
    if prior_act is None:
        return {"sub": cleaned_sub}
    sanitized_prior, _ = _sanitize_act_chain(prior_act, max_depth=max_depth - 1)
    return {"sub": cleaned_sub, "act": dict(sanitized_prior)}


def peek_unverified_jwt_issuer(raw_token: str) -> str | None:
    """Read the unverified 'iss' string from a 3-segment compact JWS for verification routing only."""
    parts: Final = raw_token.split(".")
    if len(parts) != 3 or not parts[0] or not parts[1]:
        return None
    padding: Final = "=" * (-len(parts[1]) % 4)
    try:
        decoded_bytes: Final = base64.urlsafe_b64decode(parts[1] + padding)
        payload_obj: Final = _DECODED_JSON.validate_json(decoded_bytes)
    except Exception:  # noqa: BLE001  # malformed untrusted payload falls through to strict verification
        return None
    mapping: Final = as_str_mapping(payload_obj)
    if mapping is None:
        return None
    iss: Final = mapping.get("iss")
    return iss if isinstance(iss, str) and iss else None


def _non_empty_str(value: object) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _non_empty_strs(value: object) -> frozenset[str]:
    if isinstance(value, (list, tuple)):
        items: Final = _OBJECT_LIST_ADAPTER.validate_python(value)
        return frozenset(item for item in map(_non_empty_str, items) if item is not None)
    single: Final = _non_empty_str(value)
    return frozenset() if single is None else frozenset({single})


def _resolve_clamped_exp(now: int, effective_ttl: int, raw_incoming_exp: object) -> int:
    candidate_exp: Final = now + effective_ttl
    if raw_incoming_exp is None:
        return candidate_exp
    if isinstance(raw_incoming_exp, bool) or not isinstance(raw_incoming_exp, (int, float)):
        raise HTTPException(
            status_code=401,
            detail={"error": "Incoming end-user token carries an invalid 'exp' claim"},
        )
    if not math.isfinite(raw_incoming_exp):
        raise HTTPException(
            status_code=401,
            detail={"error": "Incoming end-user token carries an invalid 'exp' claim"},
        )
    clamped: Final = min(candidate_exp, int(raw_incoming_exp))
    if clamped <= now:
        raise HTTPException(
            status_code=401,
            detail={"error": "Incoming end-user token has expired"},
        )
    return clamped


def get_mcp_jwt_signer() -> Optional["MCPJWTSigner"]:
    """Return the newest live MCPJWTSigner, or None if none is active."""
    return next(iter(get_active_mcp_jwt_signers()), None)


def get_active_mcp_jwt_signers() -> tuple["MCPJWTSigner", ...]:
    """Return the MCPJWTSigner guardrails registered with the proxy, newest first.

    Deleted or replaced signers drop out of signing and JWKS at once.
    """
    return tuple(
        cb
        for cb in reversed(litellm.logging_callback_manager.get_custom_loggers_for_type(MCPJWTSigner))
        if isinstance(cb, MCPJWTSigner)
    )


def get_signing_mcp_jwt_signers() -> tuple["MCPJWTSigner", ...]:
    return tuple(signer for signer in get_active_mcp_jwt_signers() if signer.config_error is None)


def get_all_mcp_jwt_jwks() -> Mapping[str, Sequence[Mapping[str, str]]]:
    """Return deduplicated JWKS entries across all active MCPJWTSigner instances that can sign."""
    keys_by_kid: Final[dict[str, Mapping[str, str]]] = {}  # mutable-ok: deduplicates JWK entries by kid
    for signer in get_signing_mcp_jwt_signers():
        for jwk in signer.get_jwks().get("keys", ()):
            kid = jwk.get("kid", "")
            if kid and kid not in keys_by_kid:
                keys_by_kid[kid] = jwk
    return {"keys": list(keys_by_kid.values())}


def get_all_mcp_jwt_signing_algorithms() -> tuple[str, ...]:
    """Return deduplicated signing algorithms across all active MCPJWTSigner instances that can sign."""
    return tuple(dict.fromkeys(signer.signing_algorithm for signer in get_signing_mcp_jwt_signers()))


def _act_subject(user_api_key_dict: UserAPIKeyAuth) -> str:
    return user_api_key_dict.team_id or user_api_key_dict.org_id or "litellm-proxy"


def _read_key_bytes_from_material(key_material: str) -> bytes:
    if key_material.startswith("file://"):
        path: Final = key_material[len("file://") :]
        with open(path, "rb") as f:
            return f.read()
    return key_material.encode("utf-8")


def _load_private_key_from_env(env_var: str) -> _SigningPrivateKey:
    """Load an RSA or Ed25519 private key from an env var (PEM string or file:// path)."""
    key_material: Final = os.environ.get(env_var, "")
    if not key_material:
        raise ValueError(f"MCPJWTSigner: environment variable '{env_var}' is set but empty.")
    try:
        loaded: Final = serialization.load_pem_private_key(_read_key_bytes_from_material(key_material), password=None)
    except OSError as exc:
        raise ValueError(
            f"MCPJWTSigner: could not read the key file that {env_var} names: {exc.strerror or type(exc).__name__}"
        ) from exc
    except (TypeError, ValueError, UnsupportedAlgorithm) as exc:
        raise ValueError(f"MCPJWTSigner: could not load the private key that {env_var} holds: {exc}") from exc
    if isinstance(loaded, (RSAPrivateKey, Ed25519PrivateKey)):
        return loaded
    raise ValueError(
        f"MCPJWTSigner: '{env_var}' holds an unsupported {type(loaded).__name__}; expected an RSA or Ed25519 key."
    )


def _generate_rsa_key_pair() -> RSAPrivateKey:
    """Generate a new RSA-2048 private key."""
    return rsa.generate_private_key(
        public_exponent=65537,
        key_size=2048,
    )


def _int_to_base64url(n: int) -> str:
    """Encode an integer as a base64url string (no padding)."""
    byte_length: Final = (n.bit_length() + 7) // 8
    return base64.urlsafe_b64encode(n.to_bytes(byte_length, byteorder="big")).rstrip(b"=").decode("ascii")


def _compute_kid(public_key: _SigningPublicKey) -> str:
    """Derive a key ID from the public key's DER encoding (SHA-256, first 16 hex chars)."""
    der_bytes: Final = public_key.public_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return hashlib.sha256(der_bytes).hexdigest()[:16]


async def _fetch_jwks(jwks_uri: str, timeout: float | httpx.Timeout | None = None) -> object:
    """
    Fetch and cache a JWKS from the given URI.

    Results are cached for _JWKS_CACHE_TTL seconds to avoid hammering the IdP.
    """
    now: Final = time.time()
    cached: Final = _jwks_cache.get(jwks_uri)
    if cached is not None:
        keys, fetched_at = cached
        if now - fetched_at < _JWKS_CACHE_TTL:
            return keys

    from litellm.llms.custom_httpx.http_handler import (
        get_async_httpx_client,
        httpxSpecialProvider,
    )

    client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.Oauth2Check)
    resp: Final = await client.get(jwks_uri, headers={"Accept": "application/json"}, timeout=timeout)
    resp.raise_for_status()
    jwks_body: Final = decoded_json_object(_DECODED_JSON.validate_python(resp.json()))
    fetched_keys: Final = jwks_body.get("keys", [])
    _jwks_cache[jwks_uri] = (fetched_keys, now)
    return fetched_keys


async def _fetch_oidc_discovery(
    discovery_uri: str, timeout: float | httpx.Timeout | None = None
) -> _OIDCDiscoveryDocument:
    """Fetch an OIDC discovery document and return its parsed JSON."""
    from litellm.llms.custom_httpx.http_handler import (
        get_async_httpx_client,
        httpxSpecialProvider,
    )

    client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.Oauth2Check)
    resp: Final = await client.get(discovery_uri, headers={"Accept": "application/json"}, timeout=timeout)
    resp.raise_for_status()
    document: Final[_OIDCDiscoveryDocument] = resp.json()
    return document


class MCPJWTSigner(CustomGuardrail):
    """
    Built-in LiteLLM guardrail that signs outbound MCP requests with a
    LiteLLM-issued RS256 JWT, enabling zero trust authentication.

    MCP servers verify tokens using liteLLM's OIDC discovery endpoint and
    JWKS endpoint rather than trusting each upstream IdP directly.

    The signed JWT carries:
      - iss: LiteLLM issuer identifier
      - aud: MCP audience (configurable)
      - sub: End-user identity (resolved via end_user_claim_sources, RFC 8693)
      - act: Actor/agent identity (team_id or org_id, RFC 8693 delegation)
      - scope: Tool-level access scopes (configurable via allowed_scopes)
      - iat, exp, nbf: Standard timing claims

    Feature set:
      FR-5:  Verify + re-sign (access_token_discovery_uri, token_introspection_endpoint)
      FR-9:  Debug headers (debug_headers)
      FR-10: Configurable scopes (allowed_scopes)
      FR-12: Configurable end-user identity mapping (end_user_claim_sources)
      FR-13: Claim operations (add_claims, set_claims, remove_claims)
      FR-14: Two-token model (channel_token_audience, channel_token_ttl)
      FR-15: Incoming claim validation (required_claims, optional_claims)
    """

    ALGORITHM: Final = "RS256"
    EDDSA_ALGORITHM: Final = "EdDSA"
    DEFAULT_TTL: Final = 300
    DEFAULT_AUDIENCE: Final = "mcp"
    SIGNING_KEY_ENV: Final = "MCP_JWT_SIGNING_KEY"

    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:
        return [GuardrailEventHooks.pre_mcp_call, GuardrailEventHooks.pre_a2a_call]

    def __init__(
        self,
        # Core signing config
        issuer: str | None = None,
        audience: str | Sequence[str] | None = None,
        ttl_seconds: int | None = None,
        # FR-5: Verify + re-sign
        access_token_discovery_uri: str | None = None,
        token_introspection_endpoint: str | None = None,
        verify_issuer: str | Sequence[str] | None = None,
        verify_audience: str | Sequence[str] | None = None,
        # FR-12: End-user identity mapping
        end_user_claim_sources: list[str] | None = None,
        # FR-13: Claim operations
        add_claims: Mapping[str, object] | None = None,
        set_claims: Mapping[str, object] | None = None,
        remove_claims: list[str] | None = None,
        # FR-14: Two-token model
        channel_token_audience: str | None = None,
        channel_token_ttl: int | None = None,
        # FR-15: Incoming claim validation
        required_claims: list[str] | None = None,
        optional_claims: list[str] | None = None,
        # FR-9: Debug headers
        debug_headers: bool = False,
        # FR-10: Configurable scopes
        allowed_scopes: list[str] | None = None,
        a2a_target_header: str | None = None,
        end_user_token_header: str | None = None,
        max_act_chain_depth: int | None = None,
        config_error: str | None = None,
        **kwargs: Unpack[_CustomGuardrailOptions],
    ) -> None:
        options: Final[_CustomGuardrailOptions] = {
            "supported_event_hooks": list(self.get_supported_event_hooks()),
            **kwargs,
        }
        super().__init__(**options)

        key_material: Final = os.environ.get(self.SIGNING_KEY_ENV) if config_error is None else None
        if key_material:
            self._private_key: _SigningPrivateKey = _load_private_key_from_env(self.SIGNING_KEY_ENV)
            self._persistent_key: bool = True
            verbose_proxy_logger.info("MCPJWTSigner: loaded signing key from env var %s", self.SIGNING_KEY_ENV)
        else:
            self._private_key = _generate_rsa_key_pair()
            self._persistent_key = False
            if config_error is None:
                verbose_proxy_logger.info(
                    "MCPJWTSigner: auto-generated RSA-2048 keypair (set %s to use your own key)",
                    self.SIGNING_KEY_ENV,
                )

        self._public_key: _SigningPublicKey = self._private_key.public_key()
        self._kid = _compute_kid(self._public_key)

        # --- Core config ---
        self.issuer: str = (
            issuer or os.environ.get("MCP_JWT_ISSUER") or os.environ.get("LITELLM_EXTERNAL_URL") or "litellm"
        )
        self.audience: str | Sequence[str] = audience or os.environ.get("MCP_JWT_AUDIENCE") or self.DEFAULT_AUDIENCE
        resolved_ttl: Final = int(
            ttl_seconds if ttl_seconds is not None else os.environ.get("MCP_JWT_TTL_SECONDS", str(self.DEFAULT_TTL))
        )
        if resolved_ttl <= 0:
            raise ValueError(f"MCPJWTSigner: ttl_seconds must be > 0, got {resolved_ttl}")
        self.ttl_seconds: int = resolved_ttl

        # --- FR-5: Verify + re-sign ---
        self.access_token_discovery_uri: str | None = access_token_discovery_uri
        self.token_introspection_endpoint: str | None = token_introspection_endpoint
        self.verify_issuer: str | Sequence[str] | None = verify_issuer
        self.verify_audience: str | Sequence[str] | None = verify_audience
        # Cached OIDC discovery document (fetched lazily, TTL = 24 h)
        self._oidc_discovery_doc: _OIDCDiscoveryDocument | None = None
        self._oidc_discovery_fetched_at: float = 0.0

        # --- FR-12: End-user identity mapping ---
        # Default chain: try incoming JWT sub, fall back to litellm user_id
        self.end_user_claim_sources: list[str] = end_user_claim_sources or [
            "token:sub",
            "litellm:user_id",
        ]

        # --- FR-13: Claim operations ---
        self.add_claims: Mapping[str, object] = add_claims or {}
        self.set_claims: Mapping[str, object] = set_claims or {}
        self.remove_claims: list[str] = remove_claims or []

        # --- FR-14: Two-token model ---
        self.channel_token_audience: str | None = channel_token_audience
        self.channel_token_ttl: int = channel_token_ttl if channel_token_ttl is not None else self.ttl_seconds

        # --- FR-15: Incoming claim validation ---
        self.required_claims: list[str] = required_claims or []
        self.optional_claims: list[str] = optional_claims or []

        # --- FR-9: Debug headers ---
        self.debug_headers: bool = debug_headers

        # --- FR-10: Configurable scopes ---
        self.allowed_scopes: list[str] | None = allowed_scopes

        resolved_a2a_header: Final = _validated_header_option(
            "a2a_target_header", a2a_target_header or DEFAULT_A2A_TARGET_HEADER
        )
        self.a2a_target_header: str = resolved_a2a_header
        resolved_inbound_header: Final = _validated_header_option(
            "end_user_token_header", end_user_token_header or DEFAULT_END_USER_TOKEN_HEADER
        )
        self.end_user_token_header: str = resolved_inbound_header
        resolved_max_depth: Final = (
            DEFAULT_MAX_ACT_CHAIN_DEPTH if max_act_chain_depth is None else int(max_act_chain_depth)
        )
        if resolved_max_depth <= 0:
            raise ValueError(f"MCPJWTSigner: max_act_chain_depth must be > 0, got {resolved_max_depth}")
        self.max_act_chain_depth: int = resolved_max_depth
        self.config_error: str | None = config_error
        if config_error is not None:
            return

        verbose_proxy_logger.info(
            "MCPJWTSigner initialized: issuer=%s audience=%s ttl=%ds kid=%s verify=%s channel_token=%s debug=%s",
            self.issuer,
            self.audience,
            self.ttl_seconds,
            self._kid,
            bool(self.access_token_discovery_uri),
            bool(self.channel_token_audience),
            self.debug_headers,
        )

    # ------------------------------------------------------------------
    # Public helpers (used by /.well-known/jwks.json endpoint)
    # ------------------------------------------------------------------

    @property
    def signing_algorithm(self) -> str:
        """Return 'EdDSA' when loaded with an Ed25519 private key, otherwise 'RS256'."""
        return self.EDDSA_ALGORITHM if isinstance(self._private_key, Ed25519PrivateKey) else self.ALGORITHM

    @property
    def jwks_max_age(self) -> int:
        """
        Recommended Cache-Control max-age for the JWKS response (seconds).

        1 hour for persistent keys; 5 minutes for auto-generated keys so MCP
        servers re-fetch quickly after a proxy restart.
        """
        return 3600 if self._persistent_key else 300

    def get_jwks(self) -> Mapping[str, Sequence[Mapping[str, str]]]:
        """Return the JWKS entry for this signer's RSA or Ed25519 public key."""
        if isinstance(self._public_key, Ed25519PublicKey):
            raw_bytes: Final = self._public_key.public_bytes(
                encoding=serialization.Encoding.Raw,
                format=serialization.PublicFormat.Raw,
            )
            x_b64: Final = base64.urlsafe_b64encode(raw_bytes).rstrip(b"=").decode("ascii")
            return {
                "keys": [
                    {
                        "kty": "OKP",
                        "crv": "Ed25519",
                        "alg": self.EDDSA_ALGORITHM,
                        "use": "sig",
                        "kid": self._kid,
                        "x": x_b64,
                    }
                ]
            }
        public_numbers: Final = self._public_key.public_numbers()
        return {
            "keys": [
                {
                    "kty": "RSA",
                    "alg": self.ALGORITHM,
                    "use": "sig",
                    "kid": self._kid,
                    "n": _int_to_base64url(public_numbers.n),
                    "e": _int_to_base64url(public_numbers.e),
                }
            ]
        }

    # ------------------------------------------------------------------
    # FR-5: Verify + re-sign helpers
    # ------------------------------------------------------------------

    # 24-hour TTL for the OIDC discovery doc — long enough to avoid hammering
    # the IdP, short enough to pick up jwks_uri changes after key rotation.
    _OIDC_DISCOVERY_TTL = 86400

    async def _get_oidc_discovery(self) -> _OIDCDiscoveryDocument:
        """Fetch and cache the OIDC discovery document with a 24-hour TTL.

        Only caches when the doc contains a 'jwks_uri' so that a transient or
        malformed response doesn't permanently disable JWT verification.
        """
        now: Final = time.time()
        cache_expired: Final = (now - self._oidc_discovery_fetched_at) >= self._OIDC_DISCOVERY_TTL
        if (self._oidc_discovery_doc is None or cache_expired) and self.access_token_discovery_uri:
            doc: Final = await _fetch_oidc_discovery(self.access_token_discovery_uri, timeout=self.timeout)
            if "jwks_uri" in doc:
                self._oidc_discovery_doc = doc
                self._oidc_discovery_fetched_at = now
            else:
                return doc
        return self._oidc_discovery_doc or {}

    async def _verify_incoming_jwt(self, raw_token: str, *, strict: bool = False) -> dict[str, object]:
        """
        Verify an incoming Bearer JWT against the configured IdP's JWKS.

        With strict=True the verifier fails closed. It requires both verify_audience and verify_issuer
        to be configured, requires an exp claim, and requires a kid when the JWKS holds several keys.

        Returns the verified payload claims dict.
        Raises jwt.PyJWTError (or subclass) if verification fails.
        """
        if strict and not (self.verify_audience and self.verify_issuer):
            raise ValueError("MCPJWTSigner: A2A IdP JWT verification requires verify_audience and verify_issuer.")
        discovery: Final = await self._get_oidc_discovery()
        jwks_uri: Final = discovery.get("jwks_uri")
        if not jwks_uri:
            raise ValueError(
                "MCPJWTSigner: access_token_discovery_uri discovery document "
                f"at {self.access_token_discovery_uri!r} has no 'jwks_uri'."
            )

        jwks_keys: Final = await _fetch_jwks(jwks_uri, timeout=self.timeout)

        # Only read `kid` from the unverified header — never `alg`.
        # Reading `alg` from an attacker-controlled header enables algorithm
        # confusion attacks (e.g. alg:none, HS256 with the public key as secret).
        # The algorithm is determined from the JWKS key entry instead.
        unverified_header: Final = jwt.get_unverified_header(raw_token)
        kid: Final = unverified_header.get("kid")

        # Build a JWKS object and pick the matching key.
        # PyJWT's PyJWKSet handles key-type parsing and kid matching correctly.
        from jwt import PyJWKSet

        try:
            jwks_set: Final = PyJWKSet.from_dict({"keys": jwks_keys})
        except Exception as exc:
            raise jwt.exceptions.PyJWKSetError(f"Failed to parse JWKS from {jwks_uri!r}: {exc}") from exc

        if strict and not kid and len(jwks_set.keys) > 1:
            raise jwt.exceptions.PyJWKSetError(f"Token carries no kid and the JWKS at {jwks_uri!r} has several keys")

        signing_jwk = None
        for jwk_obj in jwks_set.keys:
            if not kid or jwk_obj.key_id == kid:
                signing_jwk = jwk_obj
                break

        if signing_jwk is None:
            raise jwt.exceptions.PyJWKSetError(f"No JWKS key matching kid={kid!r} at {jwks_uri!r}")

        # Use the algorithm declared by the JWKS key entry, not the token header.
        # PyJWT populates algorithm_name from the key's `alg` field; when absent
        # it infers from the key type (RSAPublicKey → RS256).
        alg: Final = getattr(signing_jwk, "algorithm_name", None) or "RS256"

        decode_options: Final[Options] = {"verify_exp": True, "verify_nbf": True}
        if strict:
            decode_options["require"] = ["exp"]
        decode_kwargs: Final[_JWTDecodeKwargs] = {
            "algorithms": [alg],
            "options": decode_options,
        }
        if self.verify_audience:
            decode_kwargs["audience"] = self.verify_audience
        else:
            decode_options["verify_aud"] = False

        if self.verify_issuer:
            decode_kwargs["issuer"] = self.verify_issuer

        payload: Final[dict[str, object]] = jwt.decode(raw_token, signing_jwk.key, **decode_kwargs)
        return payload

    async def _introspect_opaque_token(self, token: str) -> Mapping[str, object]:
        """
        Perform RFC 7662 token introspection for opaque (non-JWT) tokens.

        Returns the introspection response dict.  Raises on HTTP error or
        inactive token.
        """
        if not self.token_introspection_endpoint:
            raise ValueError(
                "MCPJWTSigner: token_introspection_endpoint is required for "
                "opaque token verification but is not configured."
            )

        from litellm.llms.custom_httpx.http_handler import (
            get_async_httpx_client,
            httpxSpecialProvider,
        )

        client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.Oauth2Check)
        resp: Final = await client.post(
            self.token_introspection_endpoint,
            data={"token": token},
            headers={"Accept": "application/json"},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        result: Final = decoded_json_object(_DECODED_JSON.validate_python(resp.json()))
        if not result.get("active", False):
            raise jwt.exceptions.ExpiredSignatureError(
                "MCPJWTSigner: incoming token is inactive (introspection returned active=false)"
            )
        return result

    # ------------------------------------------------------------------
    # FR-15: Incoming claim validation
    # ------------------------------------------------------------------

    def _validate_required_claims(
        self,
        jwt_claims: Mapping[str, object] | None,
    ) -> None:
        """
        Raise HTTP 403 if any required_claims are absent from the verified
        incoming token claims.
        """
        if not self.required_claims:
            return

        from fastapi import HTTPException

        missing: Final = [c for c in self.required_claims if not (jwt_claims or {}).get(c)]
        if missing:
            raise HTTPException(
                status_code=403,
                detail={
                    "error": (
                        f"MCPJWTSigner: incoming token is missing required claims: "
                        f"{missing}. Configure the IdP to include these claims."
                    )
                },
            )

    # ------------------------------------------------------------------
    # FR-12: End-user identity mapping
    # ------------------------------------------------------------------

    def _resolve_end_user_identity(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        jwt_claims: Mapping[str, object] | None,
    ) -> str:
        """
        Resolve the outbound JWT 'sub' using the ordered end_user_claim_sources list.

        Supported source prefixes:
          token:<claim>       — from verified incoming JWT / introspection claims
          litellm:user_id     — from UserAPIKeyAuth.user_id
          litellm:email       — from UserAPIKeyAuth.user_email
          litellm:end_user_id — from UserAPIKeyAuth.end_user_id
          litellm:team_id     — from UserAPIKeyAuth.team_id

        Falls back to a stable hash of the API token for service-account callers.
        """
        for source in self.end_user_claim_sources:
            value: str | None = None

            if source.startswith("token:"):
                claim_name = source[len("token:") :]
                raw = (jwt_claims or {}).get(claim_name)
                value = str(raw) if raw else None

            elif source == "litellm:user_id":
                uid = user_api_key_dict.user_id
                value = str(uid) if uid else None

            elif source == "litellm:email":
                email = user_api_key_dict.user_email
                value = str(email) if email else None

            elif source == "litellm:end_user_id":
                eid = user_api_key_dict.end_user_id
                value = str(eid) if eid else None

            elif source == "litellm:team_id":
                tid = user_api_key_dict.team_id
                value = str(tid) if tid else None

            else:
                verbose_proxy_logger.warning("MCPJWTSigner: unknown end_user_claim_source %r — skipping", source)
                continue

            if value:
                return value

        # Final fallback for service accounts with no user identity
        token: Final = user_api_key_dict.token or user_api_key_dict.api_key
        if token:
            return "apikey:" + hashlib.sha256(str(token).encode()).hexdigest()[:16]
        return "litellm-proxy"

    # ------------------------------------------------------------------
    # FR-10: Scope building
    # ------------------------------------------------------------------

    def _build_scope(
        self,
        raw_tool_name: str,
        call_type: CallTypesLiteral | None = None,
    ) -> str:
        """
        Build the JWT scope string.

        When allowed_scopes is configured: join them verbatim.
        Otherwise auto-generate minimal, least-privilege scopes:
          - Tool call   → mcp:tools/call  mcp:tools/<name>:call
          - No tool     → mcp:tools/list

        NOTE: tools/list is intentionally NOT granted on tool-call JWTs to
        prevent callers from enumerating tools they didn't ask to use.
        Conversely, tools/call is NOT granted on tools/list-only JWTs so an
        intercepted list token cannot be replayed to invoke tools.
        """
        if self.allowed_scopes is not None:
            return " ".join(self.allowed_scopes)

        tool_name: Final = re.sub(r"[^a-zA-Z0-9_\-]", "_", raw_tool_name) if raw_tool_name else ""
        if tool_name:
            scopes = ["mcp:tools/call", f"mcp:tools/{tool_name}:call"]
        elif call_type == "call_mcp_tool":
            # Tool-call request reached the signer without a tool name (e.g.
            # missing mcp_tool_name in hook data). Fall back to a generic
            # tools/call scope so the upstream server still accepts the
            # invocation rather than rejecting it as a tools/list-only token.
            scopes = ["mcp:tools/call"]
        else:
            scopes = ["mcp:tools/list"]
        return " ".join(scopes)

    # ------------------------------------------------------------------
    # FR-13: Claim operations
    # ------------------------------------------------------------------

    def _apply_claim_operations(self, claims: dict[str, object]) -> dict[str, object]:
        """Apply add_claims, set_claims, and remove_claims to the claim dict."""
        # add_claims: insert only when key is absent
        for k, v in self.add_claims.items():
            if k not in claims:
                claims[k] = v

        # set_claims: always override (highest priority)
        claims = {**claims, **self.set_claims}

        # remove_claims: delete listed keys
        for k in self.remove_claims:
            claims.pop(k, None)

        return claims

    # ------------------------------------------------------------------
    # FR-15: optional_claims passthrough
    # ------------------------------------------------------------------

    def _passthrough_optional_claims(
        self,
        claims: dict[str, object],
        jwt_claims: Mapping[str, object] | None,
    ) -> dict[str, object]:
        """Forward optional_claims from verified incoming token into the outbound JWT."""
        if not self.optional_claims or not jwt_claims:
            return claims
        for claim in self.optional_claims:
            if claim in jwt_claims and claim not in claims:
                claims[claim] = jwt_claims[claim]
        return claims

    # ------------------------------------------------------------------
    # Core JWT builder
    # ------------------------------------------------------------------

    def _build_claims(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        data: dict,
        jwt_claims: Mapping[str, object] | None = None,
        call_type: CallTypesLiteral | None = None,
    ) -> dict[str, object]:
        """
        Build JWT claims for the outbound MCP access token.

        Args:
            user_api_key_dict: LiteLLM auth context for the current request.
            data: Pre-call hook data dict (contains mcp_tool_name etc.).
            jwt_claims: Verified incoming IdP claims (FR-5), or LiteLLM-decoded
                        jwt_claims if available.  None for pure API-key requests.
        """
        now: Final = int(time.time())
        claims: dict[str, object] = {
            "iss": self.issuer,
            "aud": self.audience,
            "iat": now,
            "exp": now + self.ttl_seconds,
            "nbf": now,
        }

        # sub — resolved via ordered claim sources (FR-12)
        claims["sub"] = self._resolve_end_user_identity(user_api_key_dict, jwt_claims)

        # email passthrough when available from LiteLLM context
        user_email: Final = user_api_key_dict.user_email
        if user_email:
            claims["email"] = user_email

        # act — RFC 8693 delegation claim (team/org context)
        claims["act"] = {"sub": _act_subject(user_api_key_dict)}

        # end_user_id when set separately from user_id
        end_user_id: Final = user_api_key_dict.end_user_id
        if end_user_id:
            claims["end_user_id"] = end_user_id

        # scope (FR-10)
        raw_tool_name: Final[str] = data.get("mcp_tool_name", "")
        claims["scope"] = self._build_scope(raw_tool_name, call_type=call_type)

        # optional_claims passthrough (FR-15)
        claims = self._passthrough_optional_claims(claims, jwt_claims)

        # Claim operations — applied last so admin overrides take effect (FR-13)
        claims = self._apply_claim_operations(claims)

        return claims

    def _build_channel_token_claims(
        self,
        base_claims: Mapping[str, object],
    ) -> dict[str, object]:
        """
        Build claims for the channel token (FR-14 two-token model).

        Inherits sub/act/scope from the access token but uses a separate
        audience and TTL so the transport layer and resource layer receive
        purpose-bound credentials.
        """
        now: Final = int(time.time())
        return {
            **base_claims,
            "aud": self.channel_token_audience,
            "iat": now,
            "exp": now + self.channel_token_ttl,
            "nbf": now,
        }

    # ------------------------------------------------------------------
    # FR-9: Debug header
    # ------------------------------------------------------------------

    @staticmethod
    def _build_debug_header(claims: _DebugHeaderClaims, kid: str) -> str:
        """
        Build the x-litellm-mcp-debug header value.

        Format: v=1; kid=<kid>; sub=<sub>; iss=<iss>; exp=<exp>; scope=<scope>
        Scope is truncated to 80 chars for header safety.
        """
        sub: Final = claims.get("sub", "")
        iss: Final = claims.get("iss", "")
        exp: Final = claims.get("exp", 0)
        scope = claims.get("scope", "")
        if len(scope) > 80:
            scope = scope[:77] + "..."
        return f"v=1; kid={kid}; sub={sub}; iss={iss}; exp={exp}; scope={scope}"

    def _require_valid_config(self) -> None:
        if self.config_error is not None:
            raise HTTPException(
                status_code=500,
                detail={
                    "error": f"MCPJWTSigner guardrail '{self.guardrail_name}' signs nothing until a proxy admin fixes "
                    "its configuration. The proxy log says which setting is wrong."
                },
            )

    def _sign_jwt(self, claims: Mapping[str, object], *, typ: str | None = None) -> str:
        """Sign claims using the configured private key, algorithm, and kid header."""
        self._require_valid_config()
        headers: Final = {"kid": self._kid} if typ is None else {"kid": self._kid, "typ": typ}
        return jwt.encode(
            dict(claims),
            self._private_key,
            algorithm=self.signing_algorithm,
            headers=headers,
        )

    def _mcp_audiences(self) -> frozenset[str]:
        return (
            _non_empty_strs(self.audience)
            | _non_empty_strs(self.channel_token_audience)
            | _non_empty_strs(self.set_claims.get("aud"))
        )

    def _gateway_mcp_audiences(self) -> frozenset[str]:
        return frozenset[str]().union(*(signer._mcp_audiences() for signer in (self, *get_active_mcp_jwt_signers())))

    def _find_gateway_signer(self, kid: object) -> Optional["MCPJWTSigner"]:
        if kid == self._kid:
            return self
        return next((signer for signer in get_signing_mcp_jwt_signers() if signer._kid == kid), None)

    def _check_introspected_claims(self, claims: Mapping[str, object]) -> None:
        if _non_empty_strs(claims.get("aud")).isdisjoint(_non_empty_strs(self.verify_audience)):
            raise jwt.InvalidAudienceError("Introspected token audience is not in verify_audience")
        if _non_empty_str(claims.get("iss")) not in _non_empty_strs(self.verify_issuer):
            raise jwt.InvalidIssuerError("Introspected token issuer is not in verify_issuer")
        raw_nbf: Final = claims.get("nbf")
        if raw_nbf is None:
            return
        if isinstance(raw_nbf, bool) or not isinstance(raw_nbf, (int, float)) or not math.isfinite(raw_nbf):
            raise jwt.InvalidTokenError("Introspected token carries an invalid 'nbf' claim")
        if raw_nbf > time.time():
            raise jwt.ImmatureSignatureError("Introspected token is not yet valid")

    def _verify_self_issued_jwt(
        self,
        raw_token: str,
        *,
        target_audience: str,
        caller_agent_audiences: frozenset[str] = frozenset(),
    ) -> Mapping[str, object]:
        """Verify a gateway-signed A2A JWT from an upstream hop against this signer's public key."""
        unverified_header: Final = jwt.get_unverified_header(raw_token)
        if unverified_header.get("typ") != A2A_JWT_TYP:
            raise jwt.InvalidTokenError("Gateway-issued JWT is not an A2A token")
        header_kid: Final = unverified_header.get("kid")
        verifier: Final = self if header_kid is None else self._find_gateway_signer(header_kid)
        if verifier is None:
            raise jwt.InvalidTokenError("Unknown kid on gateway-issued JWT")

        decode_options: Final[Options] = {
            "verify_signature": True,
            "verify_exp": True,
            "verify_nbf": True,
            "verify_aud": False,
            "require": ["iss", "sub", "aud", "exp"],
        }
        decoded: Final[object] = jwt.decode(
            raw_token,
            verifier._public_key,
            algorithms=[verifier.signing_algorithm],
            issuer=self.issuer,
            options=decode_options,
        )
        payload: Final = as_str_mapping(decoded)
        if payload is None:
            raise jwt.DecodeError("Decoded JWT payload must be an object")

        incoming_aud: Final = _non_empty_str(payload.get("aud"))
        if incoming_aud is None:
            raise jwt.InvalidAudienceError("Gateway-issued JWT requires a non-empty string 'aud'")
        if incoming_aud in self._gateway_mcp_audiences():
            raise jwt.InvalidAudienceError("Gateway-issued MCP audience cannot be used for A2A authentication")
        if incoming_aud == target_audience:
            raise jwt.InvalidAudienceError("Direct self-replay of gateway-issued A2A JWT is not permitted")
        if incoming_aud not in caller_agent_audiences:
            raise jwt.InvalidAudienceError("Gateway-issued A2A JWT audience does not match calling agent")
        return payload

    async def _verify_a2a_incoming_token(
        self,
        raw_token: str,
        *,
        target_audience: str,
        caller_agent_audiences: frozenset[str] = frozenset(),
    ) -> _VerifiedIncomingToken:
        """Verify an incoming A2A end-user token on a fail-closed basis."""
        token: Final = raw_token.strip()
        if not token:
            raise HTTPException(
                status_code=401,
                detail={"error": "Missing end-user token for A2A request"},
            )

        is_jws: Final = token.count(".") == 2
        if is_jws:
            unverified_iss: Final = peek_unverified_jwt_issuer(token)
            if unverified_iss == self.issuer:
                try:
                    self_claims: Final = self._verify_self_issued_jwt(
                        token,
                        target_audience=target_audience,
                        caller_agent_audiences=caller_agent_audiences,
                    )
                except (jwt.PyJWTError, ValueError, TypeError) as exc:
                    verbose_proxy_logger.warning(
                        "MCPJWTSigner: gateway-chained A2A JWT verification failed (%s)",
                        type(exc).__name__,
                    )
                    raise HTTPException(
                        status_code=401,
                        detail={"error": "A2A gateway-chained JWT verification failed"},
                    ) from exc
                return _VerifiedIncomingToken(claims=self_claims, is_gateway_chain=True)

            if not self.access_token_discovery_uri:
                raise HTTPException(
                    status_code=401,
                    detail={"error": "A2A JWT verification requires access_token_discovery_uri"},
                )
            try:
                external_claims: Final = await self._verify_incoming_jwt(token, strict=True)
            except (jwt.PyJWTError, ValueError, TypeError, httpx.HTTPError) as exc:
                verbose_proxy_logger.warning(
                    "MCPJWTSigner: A2A incoming JWT verification failed (%s)",
                    type(exc).__name__,
                )
                raise HTTPException(
                    status_code=401,
                    detail={"error": "A2A incoming JWT verification failed"},
                ) from exc
            return _VerifiedIncomingToken(claims=external_claims, is_gateway_chain=False)

        if not self.token_introspection_endpoint:
            raise HTTPException(
                status_code=401,
                detail={"error": "A2A opaque token verification requires token_introspection_endpoint"},
            )
        if not (self.verify_audience and self.verify_issuer):
            raise HTTPException(
                status_code=401,
                detail={"error": "A2A opaque token verification requires verify_audience and verify_issuer"},
            )
        try:
            introspected_claims: Final = await self._introspect_opaque_token(token)
            self._check_introspected_claims(introspected_claims)
        except (jwt.PyJWTError, ValueError, TypeError, httpx.HTTPError) as exc:
            verbose_proxy_logger.warning(
                "MCPJWTSigner: A2A opaque token introspection failed (%s)",
                type(exc).__name__,
            )
            raise HTTPException(
                status_code=401,
                detail={"error": "A2A opaque token verification failed"},
            ) from exc
        return _VerifiedIncomingToken(claims=introspected_claims, is_gateway_chain=False)

    def _resolve_a2a_end_user_sub(
        self,
        verified: _VerifiedIncomingToken,
    ) -> str:
        """Resolve outbound sub strictly from verified token claims without falling back to LiteLLM key fields."""
        if verified.is_gateway_chain:
            chained_sub: Final = _non_empty_str(verified.claims.get("sub"))
            if chained_sub is not None:
                return chained_sub
            raise HTTPException(
                status_code=401,
                detail={"error": "Gateway-chained A2A JWT is missing a valid 'sub' claim"},
            )

        token_sources: Final = tuple(
            source[len("token:") :] for source in self.end_user_claim_sources if source.startswith("token:")
        )
        claim_names: Final = token_sources or ("sub",)
        for claim_name in claim_names:
            resolved = _non_empty_str(verified.claims.get(claim_name))
            if resolved is not None:
                return resolved

        raise HTTPException(
            status_code=401,
            detail={"error": "Verified end-user token is missing a valid end-user subject claim"},
        )

    def build_a2a_claims(
        self,
        *,
        user_api_key_dict: UserAPIKeyAuth,
        verified: _VerifiedIncomingToken,
        target_audience: str,
        ttl_seconds: int | None = None,
    ) -> Mapping[str, object]:
        """Build outbound A2A JWT claims with re-scoped audience, nested act chain, and clamped exp."""
        effective_ttl: Final = self.ttl_seconds if ttl_seconds is None else ttl_seconds
        if effective_ttl <= 0:
            raise ValueError(f"ttl_seconds must be > 0, got {effective_ttl}")

        now: Final = int(time.time())
        clamped_exp: Final = _resolve_clamped_exp(now, effective_ttl, verified.claims.get("exp"))
        sub: Final = self._resolve_a2a_end_user_sub(verified)

        act_sub: Final = _act_subject(user_api_key_dict)
        if "act" in verified.claims and verified.claims.get("act") is None:
            raise HTTPException(
                status_code=401,
                detail={"error": "Incoming end-user token contains a null 'act' claim"},
            )
        prior_act: Final = verified.claims.get("act")
        try:
            act_claim: Final = _build_act_claim(
                act_sub,
                prior_act,
                max_depth=self.max_act_chain_depth,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=401,
                detail={"error": "Incoming end-user token contains an invalid or over-deep 'act' chain"},
            ) from exc

        base_claims: Final[dict[str, object]] = {  # mutable-ok: passed through claim-operation helpers
            "iss": self.issuer,
            "aud": target_audience,
            "sub": sub,
            "act": act_claim,
            "iat": now,
            "nbf": now,
            "exp": clamped_exp,
        }
        if self.allowed_scopes is not None:
            base_claims["scope"] = " ".join(self.allowed_scopes)

        with_optional: Final = self._passthrough_optional_claims(base_claims, verified.claims)
        protected: Final = {k: with_optional[k] for k in _A2A_PROTECTED_CLAIMS if k in with_optional}
        return {**self._apply_claim_operations(dict(with_optional)), **protected}

    async def sign_a2a_request(
        self,
        *,
        user_api_key_dict: UserAPIKeyAuth,
        raw_token: str | None,
        target_audience: str,
        target_header: str | None = None,
        ttl_seconds: int | None = None,
        caller_agent_audiences: frozenset[str] = frozenset(),
    ) -> A2ASignedResult:
        """Verify an incoming end-user token on a fail-closed basis and mint an A2A gateway JWT."""
        self._require_valid_config()
        resolved_header: Final = validate_jwt_header_name(target_header or self.a2a_target_header)
        cleaned_audience: Final = target_audience.strip()
        if not cleaned_audience:
            raise ValueError("target_audience must be a non-empty string")
        if cleaned_audience in self._gateway_mcp_audiences():
            raise ValueError("target_audience must not be an MCP audience of an active MCPJWTSigner")

        if raw_token is None or not raw_token.strip():
            raise HTTPException(
                status_code=401,
                detail={"error": "Missing end-user token for A2A request"},
            )

        verified: Final = await self._verify_a2a_incoming_token(
            raw_token,
            target_audience=cleaned_audience,
            caller_agent_audiences=caller_agent_audiences,
        )
        if not verified.is_gateway_chain:
            self._validate_required_claims(verified.claims)

        claims: Final = self.build_a2a_claims(
            user_api_key_dict=user_api_key_dict,
            verified=verified,
            target_audience=cleaned_audience,
            ttl_seconds=ttl_seconds,
        )
        signed_token: Final = self._sign_jwt(claims, typ=A2A_JWT_TYP)
        header_value: Final = f"Bearer {signed_token}" if resolved_header.lower() == "authorization" else signed_token
        act_mapping: Final = as_str_mapping(claims.get("act"))
        verbose_proxy_logger.debug(
            "MCPJWTSigner: signed A2A JWT sub=%s act=%s aud=%s exp=%s chain=%s header=%s",
            claims.get("sub"),
            act_mapping.get("sub") if act_mapping is not None else None,
            claims.get("aud"),
            claims.get("exp"),
            verified.is_gateway_chain,
            resolved_header,
        )
        return A2ASignedResult(
            token=signed_token,
            claims=claims,
            headers={resolved_header: header_value},
            target_header=resolved_header,
        )

    # ------------------------------------------------------------------
    # Guardrail hook
    # ------------------------------------------------------------------

    @log_guardrail_information
    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict,
        call_type: CallTypesLiteral,
    ) -> Exception | str | dict | None:
        """
        Verifies the incoming token (when configured), validates required claims,
        then signs an outbound JWT and injects it as the Authorization header.

        Signs outbound MCP tool calls and tools/list requests.
        """
        if call_type not in _MCP_JWT_CALL_TYPES:
            return data
        if call_type == "list_mcp_tools" and "extra_headers" not in data:
            return data

        hook_data: Final = dict(data)
        if call_type == "list_mcp_tools":
            hook_data["mcp_tool_name"] = ""

        # ------------------------------------------------------------------
        # FR-5: Verify incoming token before re-signing
        # ------------------------------------------------------------------
        jwt_claims: Mapping[str, object] | None = None
        raw_token: Final[str | None] = hook_data.get("incoming_bearer_token")

        if self.access_token_discovery_uri and raw_token:
            # Three-dot pattern → JWT;  otherwise opaque.
            is_jwt: Final = raw_token.count(".") == 2
            try:
                if is_jwt:
                    jwt_claims = await self._verify_incoming_jwt(raw_token)
                elif self.token_introspection_endpoint:
                    jwt_claims = await self._introspect_opaque_token(raw_token)
                else:
                    verbose_proxy_logger.warning(
                        "MCPJWTSigner: access_token_discovery_uri is set but the "
                        "incoming token appears to be opaque and no "
                        "token_introspection_endpoint is configured. "
                        "Proceeding without incoming token verification."
                    )
            except Exception as exc:
                verbose_proxy_logger.error("MCPJWTSigner: incoming token verification failed: %s", exc)
                from fastapi import HTTPException

                raise HTTPException(
                    status_code=401,
                    detail={"error": (f"MCPJWTSigner: incoming token verification failed: {exc}")},
                )
        elif not raw_token and self.access_token_discovery_uri:
            verbose_proxy_logger.debug(
                "MCPJWTSigner: access_token_discovery_uri configured but no Bearer "
                "token found in request (API-key auth request — skipping verification)."
            )

        # Fall back to LiteLLM-decoded JWT claims (available when proxy uses JWT auth).
        if jwt_claims is None:
            jwt_claims = user_api_key_dict.jwt_claims

        # ------------------------------------------------------------------
        # FR-15: Validate required claims
        # ------------------------------------------------------------------
        self._validate_required_claims(jwt_claims)

        # ------------------------------------------------------------------
        # Build outbound access token
        # ------------------------------------------------------------------
        claims: Final = self._build_claims(user_api_key_dict, hook_data, jwt_claims, call_type=call_type)

        signed_token: Final = self._sign_jwt(claims)

        # Merge into existing extra_headers — a prior guardrail in the chain may
        # have already injected tracing headers or correlation IDs.
        existing_headers: Final[dict[str, str]] = hook_data.get("extra_headers") or {}
        new_headers: Final[dict[str, str]] = {
            **existing_headers,
            "Authorization": f"Bearer {signed_token}",
        }

        # ------------------------------------------------------------------
        # FR-14: Two-token model — channel token
        # ------------------------------------------------------------------
        if self.channel_token_audience:
            channel_claims: Final = self._build_channel_token_claims(claims)
            channel_token: Final = self._sign_jwt(channel_claims)
            new_headers["x-mcp-channel-token"] = f"Bearer {channel_token}"

        # ------------------------------------------------------------------
        # FR-9: Debug header
        # ------------------------------------------------------------------
        if self.debug_headers:
            debug_claims: Final[_DebugHeaderClaims] = claims
            new_headers["x-litellm-mcp-debug"] = self._build_debug_header(debug_claims, self._kid)

        hook_data["extra_headers"] = new_headers

        logged_claims: Final[_SignedClaimSummary] = claims
        verbose_proxy_logger.debug(
            "MCPJWTSigner: signed JWT sub=%s act=%s tool=%s exp=%d verified=%s channel=%s call_type=%s",
            logged_claims.get("sub"),
            logged_claims.get("act", {}).get("sub"),
            hook_data.get("mcp_tool_name"),
            logged_claims["exp"],
            jwt_claims is not None,
            bool(self.channel_token_audience),
            call_type,
        )

        return hook_data


_TAG_SOURCES: Final = ("metadata", "team_metadata", "project_metadata")


def _string_tags(metadata: object) -> tuple[str, ...]:
    tags: Final = (as_str_mapping(metadata) or {}).get("tags")
    if not isinstance(tags, list):
        return ()
    return tuple(tag for tag in _OBJECT_LIST_ADAPTER.validate_python(tags) if isinstance(tag, str))


def _inherited_tags(user_api_key_dict: UserAPIKeyAuth) -> tuple[str, ...]:
    """The caller's key, team, and project tags, reading only the string entries of each stored ``tags`` list."""
    stored: Final = user_api_key_dict.model_dump(include=set(_TAG_SOURCES))
    tags: Final = itertools.chain.from_iterable(_string_tags(stored.get(source)) for source in _TAG_SOURCES)
    return tuple(tag for tag in dict.fromkeys(tags) if not is_system_tag(tag))


@functools.lru_cache(maxsize=8)
def _owning_server_prefixes(literal_heads: tuple[str, ...], known_prefixes: frozenset[str]) -> Mapping[str, str | None]:
    """The longest of ``known_prefixes`` each of ``literal_heads`` carries, or None when it carries none.
    Resolved once for a whole registry, so listing many servers does not rescan every prefix per server."""
    from litellm.proxy.mcp_server.utils import MCP_TOOL_PREFIX_SEPARATOR

    longest_first: Final = sorted(known_prefixes, key=len, reverse=True)
    return {
        head: next(
            (prefix for prefix in longest_first if head.startswith(f"{prefix}{MCP_TOOL_PREFIX_SEPARATOR}")), None
        )
        for head in literal_heads
    }


def _policy_tool_models_for_server(
    server_tool_prefixes: Sequence[str], known_server_tool_prefixes: frozenset[str]
) -> tuple[str, ...]:
    """The MCP tool models policy attachments are scoped to that can name a tool of the server answering
    to ``server_tool_prefixes``, given the normalized prefixes of every registered server. A model is
    judged by its text up to the first ``*``: it is kept when the longest known prefix of that text is
    this server's, so a server aliased ``docs`` never signs for a tool of one aliased ``docs-prod``, or
    when a wildcard follows and this server's own prefix extends that text, as ``docs-*`` also covers
    the tools of ``docs-prod``. A model whose text carries no registered prefix names no server's tool
    and is dropped. A listing names no tool, so it is matched as each of these to keep a policy scoped
    to one tool signing the listing that makes the tool callable."""
    from litellm.proxy.mcp_server.utils import MCP_TOOL_PREFIX_SEPARATOR, normalize_server_name
    from litellm.proxy.policy_engine.attachment_registry import get_attachment_registry

    own_prefixes: Final = frozenset(normalize_server_name(prefix) for prefix in server_tool_prefixes if prefix)
    models: Final = itertools.chain.from_iterable(
        attachment.models or () for attachment in get_attachment_registry().get_all_attachments()
    )
    patterns: Final = {
        model: model.removeprefix(MCP_SPEND_LOG_MODEL_PREFIX).partition("*")
        for model in models
        if model.startswith(MCP_SPEND_LOG_MODEL_PREFIX)
    }
    owners: Final = _owning_server_prefixes(
        tuple(dict.fromkeys(literal_head for literal_head, _, _ in patterns.values())),
        known_server_tool_prefixes | own_prefixes,
    )
    return tuple(
        model
        for model, (literal_head, wildcard, _) in patterns.items()
        if owners[literal_head] in own_prefixes
        or (
            bool(wildcard)
            and any(f"{prefix}{MCP_TOOL_PREFIX_SEPARATOR}".startswith(literal_head) for prefix in own_prefixes)
        )
    )


def _models_attached_to_caller(
    models: Sequence[str], user_api_key_dict: UserAPIKeyAuth, selection_data: Mapping[str, object]
) -> tuple[str, ...]:
    """Those of ``models`` an attachment whose team, key and tag scope admits the caller is scoped to. One
    pass over the attachments, so the policy resolver only runs for models that can enable the signer
    for this caller instead of once per tool-scoped attachment of every other team."""
    from litellm.proxy.litellm_pre_call_utils import policy_match_context
    from litellm.proxy.policy_engine.attachment_registry import get_attachment_registry
    from litellm.proxy.policy_engine.policy_matcher import PolicyMatcher

    wanted: Final = frozenset(models)
    if not wanted:
        return ()
    scoped: Final = itertools.chain.from_iterable(
        ((attachment.to_policy_scope(), model) for model in wanted.intersection(attachment.models or ()))
        for attachment in get_attachment_registry().get_all_attachments()
    )
    admitted: Final = frozenset(
        model
        for scope, model in scoped
        if PolicyMatcher.scope_matches(
            scope=scope,
            context=policy_match_context({**selection_data, "model": model}, "metadata", user_api_key_dict),
        )
    )
    return tuple(model for model in models if model in admitted)


async def inject_mcp_jwt_headers_for_upstream(
    user_api_key_dict: UserAPIKeyAuth | None,
    extra_headers: dict[str, str] | None = None,
    raw_headers: dict[str, str] | None = None,
    *,
    for_list_tools: bool = False,
    mcp_tool_name: str = "",
    server_guardrails: Sequence[str] = (),
    listed_tool_models: Sequence[str] = (),
    called_tool_name: str = "",
) -> dict[str, str]:
    """
    Sign outbound MCP headers when MCPJWTSigner is enabled for the caller or the MCP server.

    Used by tools/list paths that do not go through proxy pre_call_hook. ``listed_tool_models`` are the
    tool models a listing is also matched as, so a policy scoped to one of the server's tools signs it.
    ``called_tool_name`` is the tool a call is listing the server to find, so the listing is signed
    whenever that call is.
    """
    merged: Final = dict(extra_headers or {})
    signers: Final = get_active_mcp_jwt_signers()
    if not signers or user_api_key_dict is None:
        return merged

    from litellm.proxy.litellm_pre_call_utils import (
        LiteLLMProxyRequestSetup,
        add_guardrails_from_auth_metadata,
        add_guardrails_from_policy_engine,
    )
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler

    tags: Final = (
        *_inherited_tags(user_api_key_dict),
        *(
            LiteLLMProxyRequestSetup.add_request_tag_to_metadata(
                None, {name.lower(): value for name, value in (raw_headers or {}).items()}, {}
            )
            or ()
        ),
    )

    def selection_data_for(model: str) -> dict[str, object]:  # mutable-ok: the resolver writes guardrails into it
        return {
            MCP_SERVER_GUARDRAILS_KEY: list(server_guardrails),
            "model": model,
            "metadata": {
                "user_api_key_metadata": (
                    user_api_key_dict.metadata  # pyright: ignore[reportUnknownMemberType]  # untyped key metadata
                ),
                "user_api_key_team_metadata": user_api_key_dict.team_metadata,
                "user_api_key_team_id": user_api_key_dict.team_id,
                "tags": list(tags),
            },
        }

    async def enabled_signer(model: str) -> MCPJWTSigner | None:
        selection_data: Final = selection_data_for(model)
        with contextlib.suppress(HTTPException):
            add_guardrails_from_auth_metadata(user_api_key_dict, selection_data, "metadata")
        await add_guardrails_from_policy_engine(selection_data, "metadata", user_api_key_dict)
        return next(
            (
                candidate
                for candidate in signers
                if candidate.should_run_guardrail(  # pyright: ignore[reportUnknownMemberType]  # base hook leaves data untyped
                    data=selection_data, event_type=GuardrailEventHooks.pre_mcp_call
                )
            ),
            None,
        )

    async def signers_by_model() -> AsyncIterator[MCPJWTSigner | None]:
        yield await enabled_signer(f"{MCP_SPEND_LOG_MODEL_PREFIX}{mcp_tool_name or 'list_tools'}")
        if called_tool_name:
            yield await enabled_signer(f"{MCP_SPEND_LOG_MODEL_PREFIX}{called_tool_name}")
        for model in _models_attached_to_caller(listed_tool_models, user_api_key_dict, selection_data_for("")):
            yield await enabled_signer(model)

    signer: Final = await anext((enabled async for enabled in signers_by_model() if enabled is not None), None)
    if signer is None:
        return merged

    incoming_bearer_token: Final = MCPRequestHandler.guardrail_bearer_from_raw_headers(raw_headers, user_api_key_dict)

    hook_data: Final = {
        "mcp_tool_name": "" if for_list_tools else mcp_tool_name,
        "incoming_bearer_token": incoming_bearer_token.get_secret_value() if incoming_bearer_token else None,
        "extra_headers": merged,
    }
    call_type: Final[CallTypesLiteral] = "list_mcp_tools" if for_list_tools else "call_mcp_tool"
    try:
        from litellm.proxy.proxy_server import (  # noqa: PLC0415
            proxy_logging_obj as _proxy_logging,
        )

        shared_cache = _proxy_logging.internal_usage_cache.dual_cache if _proxy_logging is not None else DualCache()
    except Exception:
        shared_cache = DualCache()

    result: Final = await signer.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=shared_cache,
        data=hook_data,
        call_type=call_type,
    )
    if isinstance(result, dict) and result.get("extra_headers"):
        merged.update(result["extra_headers"])
    return merged


_tool_call_listing_for: Final[ContextVar[str]] = ContextVar("mcp_jwt_signer_tool_call_listing_for", default="")


@contextlib.contextmanager
def signing_listings_as_tool_call(tool_name: str) -> Generator[None]:
    """Sign the listings made inside as the call of ``tool_name`` is signed, since the call lists to find its tool."""
    token: Final = _tool_call_listing_for.set(tool_name)
    try:
        yield
    finally:
        _tool_call_listing_for.reset(token)


async def inject_mcp_jwt_headers_for_listing(
    listing_auths: Sequence[UserAPIKeyAuth],
    extra_headers: Mapping[str, str] | None = None,
    raw_headers: Mapping[str, str] | None = None,
    *,
    server_guardrails: Sequence[str] = (),
    server_tool_prefixes: Sequence[str] = (),
    known_server_tool_prefixes: frozenset[str] = frozenset(),
) -> dict[str, str]:  # mutable-ok: the manager keeps adding upstream headers to the result
    """``extra_headers`` signed for the first of ``listing_auths`` the signer is enabled for, else unchanged."""
    listed_tool_models: Final = _policy_tool_models_for_server(server_tool_prefixes, known_server_tool_prefixes)
    called_tool_name: Final = _tool_call_listing_for.get()
    unsigned: Final = dict(extra_headers or {})
    for listing_auth in listing_auths:
        signed = await inject_mcp_jwt_headers_for_upstream(
            user_api_key_dict=listing_auth,
            extra_headers=unsigned,
            raw_headers=dict(raw_headers) if raw_headers is not None else None,
            for_list_tools=True,
            server_guardrails=server_guardrails,
            listed_tool_models=listed_tool_models,
            called_tool_name=called_tool_name,
        )
        if signed != unsigned:
            return signed
    return unsigned
