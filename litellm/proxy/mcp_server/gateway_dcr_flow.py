"""The gateway-level DCR flow for the aggregate ``/mcp`` endpoint (``mcp_gateway_dcr``).

An OAuth-only DCR client (Claude Desktop, Claude Code, MCP Inspector) pointed at the
aggregate ``/mcp`` endpoint discovers the gateway as its authorization server (PR 1 of
this track) and then walks the flow implemented here:

1. ``POST /register``: stateless dynamic client registration. The ``client_id`` IS the
   registration: the client's redirect URIs are sealed into it with the repo's
   authenticated symmetric helper, so nothing is persisted and a forged or tampered
   client_id simply fails to open. Clients are always public (``token_endpoint_auth_method
   "none"``); PKCE S256 is what protects the code.
2. ``GET /authorize``: validates the client and redirect URI, requires S256 PKCE, and
   interposes LiteLLM sign-in. Without a session cookie the browser is sent through
   ``/sso/key/generate`` with a same-origin ``return_to`` so it lands back here after
   login. With a session, the flow parameters and the SSO user are sealed into a per-flow
   HttpOnly cookie (the same pattern as the upstream OAuth state relay) and the browser is
   sent to the connect page, where the user authorizes individual servers (vaulting those
   tokens server-side) before finishing.
3. ``POST /authorize/complete``: the deliberate finish step. A POST (not GET) bound to the
   SameSite=Lax flow cookie, so a cross-site link cannot silently mint a code with the
   victim's session, and the signed-in user must match the user sealed into the flow.
   Mints a short-lived, single-use, gateway-sealed authorization code and redirects to the
   client's registered redirect URI.
4. ``POST /token``: exchanges the code (PKCE-verified, client- and redirect-bound,
   single-use) for the identity-only session tokens of
   :mod:`.outbound_credentials.session_token`, re-validating that the litellm user is
   still active first; the ``refresh_token`` grant rotates the pair the same way.

Nothing here stores state server-side except the single-use code guard (a TTL cache
entry). Every sealed value is authenticated encryption over the proxy salt/master key
family, opened totally (bad input maps to an OAuth error, never a raise), and every
identity is a stable reference re-validated live at mint, refresh, and (in the admission
PR) tool-call time. Upstream server credentials never appear anywhere in this flow; they
are vaulted per user by the existing ``/v1/mcp`` authorize endpoints and resolved at
egress by user id.
"""

from __future__ import annotations

import hashlib
import hmac
import html
import secrets
from base64 import urlsafe_b64encode
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Final, Literal, Protocol, TypeVar
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from fastapi import HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_serializer, model_validator
from pydantic_core.core_schema import SerializerFunctionWrapHandler
from typing_extensions import NotRequired, ReadOnly, TypedDict, assert_never

from litellm._internal_context import with_service_target
from litellm._logging import verbose_logger
from litellm.caching.caching import DualCache
from litellm.proxy.auth.dpop import DPOP_ALGORITHM, DPOP_PROOF_WINDOW_SECONDS, DpopProof, open_dpop_proof
from litellm.proxy.common_utils.encrypt_decrypt_utils import (
    decrypt_bearer_token,
    decrypt_value_helper,
    encrypt_bearer_token,
    encrypt_value_helper,
)
from litellm.proxy.common_utils.html_forms.native_client_consent import (
    render_native_client_consent_page,
)
from litellm.proxy.mcp_server.catalog import catalog_operation, global_manager
from litellm.proxy.mcp_server.oauth_utils import (
    TOKEN_NO_CACHE_HEADERS,
    UPSTREAM_SCOPE_PREFIX,
    UpstreamScope,
    canonical_resource_uri,
    canonicalize_url_identity,
    decode_upstream_scope,
    get_request_base_url,
    is_loopback_redirect_host,
    validate_redirect_uri_shape,
)
from litellm.proxy.mcp_server.outbound_credentials.session_credentials import (
    SessionRefreshOpened,
    SessionSigningConfigError,
    active_session_signing_keys,
    open_session_refresh_bearer,
)
from litellm.proxy.mcp_server.outbound_credentials.session_token import (
    SESSION_ISSUER,
    SESSION_REFRESH_TTL_SECONDS,
    MintedSessionToken,
    OpenedSessionToken,
    SessionAudience,
    SessionPrincipal,
    SessionSigningKeys,
    is_session_refresh_token,
    is_session_token,
    mint_session_refresh_token,
    mint_session_token,
    open_session_refresh_token,
    open_session_token,
)
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from litellm.types.proxy.agent_identity import AgentStamp

_DCR_CLAIMS_TARGET: Final = "mcp_dcr_claims"

GATEWAY_DCR_CLIENT_ID_PREFIX: Final = "llm_dcrc_"
"""Marker prefix on every gateway-issued DCR client_id so the root authorize/token
endpoints can route an aggregate-flow request without decrypting, and existing per-server
flows (whose client_ids are upstream-issued) are never captured by the aggregate arm."""

GATEWAY_SERVER_SCOPE_PREFIX: Final = "litellm:mcp_server:"

GATEWAY_AUTH_CODE_PREFIX: Final = "llm_gcode_"
"""Marker prefix on the gateway-sealed authorization code, distinct from the bridge
``llm_bcode_`` so neither flow can consume the other's codes."""

CONNECT_FLOW_COOKIE_PREFIX: Final = "mcp_connect_flow_"
"""Per-flow HttpOnly cookie holding the sealed connect flow, keyed by a short random
handle carried in the connect-page URL (the same handle-plus-cookie pattern as the
``mcp_oauth_state_`` upstream relay, for the same reasons: replica-safe with no
server-side session store, and the sealed value never appears in a URL)."""

CONNECT_FLOW_TTL_SECONDS: Final = 600
GATEWAY_AUTH_CODE_TTL_SECONDS: Final = 120
MANUAL_DELIVERY_AUTH_CODE_TTL_SECONDS: Final = 300
"""Lifetime of a code the user delivers by hand (headless/remote client, LIT-4863 class):
copy-pasting a callback URL from a laptop browser to an SSH session is slower than a
browser redirect, so manual-delivery codes get 5 minutes instead of 2, still well under
the 10-minute ceiling RFC 6749 section 4.1.2 recommends. Single-use and PKCE binding are
unchanged, so the longer window only extends how long the legitimate holder has to paste
it, not what an observer could do with it."""
_CLAIM_TTL_BUFFER_SECONDS: Final = 60
_USED_CODE_CACHE_PREFIX: Final = "mcp_gateway_dcr_code_used:"
_USED_FLOW_CACHE_PREFIX: Final = "mcp_gateway_dcr_flow_used:"
_USED_REFRESH_CACHE_PREFIX: Final = "mcp_gateway_dcr_refresh_used:"
_REFRESH_REPLAYED_DESCRIPTION: Final = "the refresh token was already used"
_REVOKED_REFRESH_FAMILY_CACHE_PREFIX: Final = "mcp_gateway_dcr_refresh_family_revoked:"
_REFRESH_FAMILY_REVOKED_DESCRIPTION: Final = "the refresh token was revoked"

MAX_REDIRECT_URIS: Final = 4
MAX_REDIRECT_URI_LENGTH: Final = 256
MAX_CLIENT_ID_LENGTH: Final = 2048
"""Registration bounds. They exist to bound the sealed client_id, which rides inside
every session-token claim set. Four 256-character ASCII URIs seal to roughly 1.5KB;
the encoded client_id is checked against its own cap before registration succeeds.
VS Code registers four callbacks for its web and desktop environments."""

MAX_STATE_LENGTH: Final = 1024
"""Bound on the client ``state`` sealed into the flow cookie and echoed on the auth-code
redirect. An unbounded ``state`` can push the sealed cookie past the browser's ~4KB cap
(silently dropped, breaking the flow); spec clients send a short opaque value."""

MIN_CODE_VERIFIER_LENGTH: Final = 43
MAX_CODE_VERIFIER_LENGTH: Final = 128
"""RFC 7636 section 4.1 bounds for the PKCE ``code_verifier``. Enforced so an out-of-range
verifier gets a clean ``invalid_request`` instead of an opaque PKCE-mismatch."""

_UNPREFIXED: Final = ""
"""Prefix for a sealed value that carries no wire marker because it is never routed by
prefix (the connect flow lives only in its own per-handle cookie, opened by that one
handle). Named so the empty-string argument to ``_seal`` / ``_open_sealed`` reads as
deliberate rather than a typo."""

_CLIENT_RECORD_DEBUG_KEY: Final = "gateway_dcr_client"
_CONNECT_FLOW_DEBUG_KEY: Final = "gateway_connect_flow"
_AUTH_CODE_DEBUG_KEY: Final = "gateway_authorization_code"

ReloadUserFailure = Literal["unresolvable", "unavailable", "faulted", "no_active_key"]
ReloadUser = Callable[[str], Awaitable[ReloadUserFailure | None]]
VendorCredentialState = Literal["present", "absent", "unavailable"]
"""The per-user vendor credential read has three outcomes: present, absent, or unavailable."""

_DB_UNAVAILABLE_DESCRIPTION: Final = "the gateway database is unavailable; retry"
_DB_FAULTED_DESCRIPTION: Final = (
    "the gateway database reported a fault that is not a transient outage; "
    "retrying will not help until the gateway deployment is repaired"
)
_MISSING_VENDOR_CREDENTIAL_DESCRIPTION: Final = (
    "the upstream OAuth credential for this MCP server is missing or expired"
)

PROXY_API_AUDIENCE: Final[SessionAudience] = "proxy_api"
HOSTED_CLIENT_ROUTES: Final = (
    "llm_api_routes",
    "skill_hub_catalog_routes",
    "skill_hub_upload_routes",
    "hosted_connector_routes",
)
HOSTED_CREDENTIAL_TTL_SECONDS: Final = 600
"""What a proxy-API credential delivered to a hosted callback may call, and for how long: it lives on
a server rather than the user's machine, so it gets the routes a user works with (models, MCP tools and connector setup,
A2A agents, and listing, downloading and uploading Skills Hub skills), each under that user's and team's
current grants, never the key, team or user management ones nor the Skills Hub's editing, deleting,
importing, publishing, review and version ones, and expires in minutes. The rotating refresh token, which a revocation ends,
renews it. Both are bound to the key the client proved at the token endpoint (RFC 9449), so neither is
usable without it."""
_DPOP_REPLAY_CACHE_PREFIX: Final = "mcp_gateway_dcr_dpop_used:"
_DPOP_REQUIRED_DESCRIPTION: Final = (
    f"a grant for a hosted callback needs a DPoP proof ({DPOP_ALGORITHM}) for POST on the token endpoint"
)
"""The audience a native client (``lite login --pkce``, a Go CLI) asks for by sending the
proxy base URL itself as the RFC 8707 ``resource``: the grant then mints the proxy-API CLI
credential that LLM routes accept, instead of the MCP-only session pair."""

ProxyCredentialMintFailure = Literal[ReloadUserFailure, "not_a_member", "team_required"]


class MintedProxyCredential(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    key: str = Field(min_length=1)
    expires_in: int = Field(gt=0)
    user_id: str = Field(min_length=1)
    team_id: str | None = None
    user_role: str | None = None
    user_email: str | None = None
    user_alias: str | None = None


class MintProxyCredential(Protocol):
    """Injected proxy-API credential minter ``(user_id, team_id)``: reloads the user live,
    checks team membership, refuses a teamless grant for a user who has teams to pick from,
    and mints the same credential ``lite login`` mints."""

    def __call__(
        self,
        user_id: str,
        team_id: str | None,
        /,
        *,
        allowed_routes: Sequence[str] | None = None,
        expires_in: int | None = None,
        dpop_jkt: str | None = None,
        agent: AgentStamp | None = None,
    ) -> Awaitable[MintedProxyCredential | ProxyCredentialMintFailure]: ...


TOKEN_EXCHANGE_GRANT_TYPE: Final = "urn:ietf:params:oauth:grant-type:token-exchange"
JWT_BEARER_GRANT_TYPE: Final = "urn:ietf:params:oauth:grant-type:jwt-bearer"


def supported_grant_types(token_exchange_available: bool, jwt_bearer_available: bool = False) -> tuple[str, ...]:
    """The grants ``/token`` can serve on this deployment. The RFC 8693 exchange is listed
    only where the JWT auth that proves a subject token is on, backed by a database, and
    licensed, so a client never selects a grant the gateway would then refuse. The RFC 7523
    jwt-bearer grant (an ID-JAG from the identity provider) is listed only where, on top of
    that, the operator has allowlisted at least one requesting app."""
    return (
        "authorization_code",
        "refresh_token",
        *((TOKEN_EXCHANGE_GRANT_TYPE,) if token_exchange_available else ()),
        *((JWT_BEARER_GRANT_TYPE,) if jwt_bearer_available else ()),
    )


"""RFC 8693: a native client that already holds a token from the customer's identity
provider trades it for the proxy-API credential without a browser round trip."""

_IssuedTokenType = Literal["urn:ietf:params:oauth:token-type:access_token"]
ACCESS_TOKEN_TOKEN_TYPE: Final[_IssuedTokenType] = "urn:ietf:params:oauth:token-type:access_token"
SUBJECT_TOKEN_TYPES: Final = frozenset(
    {
        "urn:ietf:params:oauth:token-type:jwt",
        "urn:ietf:params:oauth:token-type:id_token",
        ACCESS_TOKEN_TOKEN_TYPE,
    }
)


class SubjectIdentity(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    user_id: str = Field(min_length=1)
    team_id: str | None = None


class SubjectTokenRefusal(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    error: Literal[
        "unsupported_grant_type",
        "invalid_request",
        "invalid_grant",
        "invalid_client",
        "invalid_scope",
        "invalid_target",
        "temporarily_unavailable",
    ]
    description: str = Field(min_length=1)


class AssertionIdentity(SubjectIdentity):
    """The litellm user an RFC 7523 assertion (an ID-JAG) stands for, plus what the grant
    tail needs from the assertion itself: the single-use key for its ``jti``, how long that
    marker must outlive it, the ``scope`` the credential is issued for, and the route groups that
    scope narrows the credential to (``None`` leaves it the full ``lite login`` credential)."""

    replay_key: str = Field(min_length=1)
    replay_ttl_seconds: int = Field(gt=0)
    scope: str | None = None
    allowed_routes: tuple[str, ...] | None = None
    agent: AgentStamp | None = None


class ExchangeSubjectToken(Protocol):
    """Injected RFC 8693 subject-token verifier ``(subject_token, request)``: proves the
    IdP token the way the proxy's own JWT auth does and names the litellm user and team it
    stands for, or says why this gateway will not take it."""

    def __call__(self, subject_token: str, request: Request, /) -> Awaitable[SubjectIdentity | SubjectTokenRefusal]: ...


class ConsentTeam(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    team_id: str = Field(min_length=1)
    team_alias: str | None = None


class LookupVendorCredential(Protocol):
    """Injected read of a user's vendor credential for one server."""

    def __call__(self, user_id: str, server: MCPServer, /) -> Awaitable[VendorCredentialState]: ...


class LookupGatewayServer(Protocol):
    def __call__(self, identifier: str, /) -> MCPServer | None: ...


class LookupServerReachability(Protocol):
    def __call__(self, user_id: str, server_id: str, /) -> Awaitable[bool]: ...


class LookupConsentTeams(Protocol):
    """Injected lookup of the teams a signed-in user may bind a proxy-API credential to."""

    def __call__(self, user_id: str, /) -> Awaitable[tuple[ConsentTeam, ...] | ReloadUserFailure]: ...


async def _refuse_proxy_credential(
    user_id: str,
    team_id: str | None,
    *,
    allowed_routes: Sequence[str] | None = None,
    expires_in: int | None = None,
    dpop_jkt: str | None = None,
    agent: AgentStamp | None = None,
) -> ProxyCredentialMintFailure:
    return "unresolvable"


async def _refuse_subject_token(subject_token: str, request: Request) -> SubjectTokenRefusal:
    return SubjectTokenRefusal(
        error="unsupported_grant_type", description="this gateway is not configured to exchange IdP tokens"
    )


class RedeemAssertion(Protocol):
    """Injected RFC 7523 assertion verifier ``(assertion, client_id, client_secret, request)``:
    proves an ID-JAG the identity provider minted for the requesting app ``client_id``,
    authenticates that app, and names the litellm user the assertion stands for, or says why
    this gateway will not take it."""

    def __call__(
        self, assertion: str, client_id: str, client_secret: str | None, request: Request, /
    ) -> Awaitable[AssertionIdentity | SubjectTokenRefusal]: ...


async def _refuse_assertion(
    assertion: str, client_id: str, client_secret: str | None, request: Request
) -> SubjectTokenRefusal:
    return SubjectTokenRefusal(
        error="unsupported_grant_type", description="this gateway is not configured to redeem identity assertions"
    )


async def _unavailable_vendor_credential(user_id: str, server: MCPServer) -> VendorCredentialState:
    return "unavailable"


async def _unreachable_server(user_id: str, server_id: str) -> bool:
    return False


async def _no_pre_claim_refusal() -> Response | None:
    return None


class GatewayDcrClient(LiteLLMBaseModel):
    """The registration record sealed into a gateway DCR ``client_id``.

    ``extra="forbid"`` so a sealed value of another type (an auth code, a connect flow)
    that happened to decrypt under the shared key can never validate as a client record:
    cross-type confusion is rejected at the model boundary, not left to differing required
    fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    redirect_uris: tuple[str, ...] = Field(min_length=1, max_length=MAX_REDIRECT_URIS)
    iat: int


_SEALED_PAYLOAD_ADAPTER: Final = TypeAdapter(Mapping[str, object])


def _legacy_server_scope_payload(payload: object) -> object:
    if not isinstance(payload, Mapping):
        return payload
    values: Final = _SEALED_PAYLOAD_ADAPTER.validate_python(payload)
    if "resource_server_id" not in values:
        return values
    if "resource_server_ids" in values:
        raise ValueError("sealed payload cannot contain both resource_server_id and resource_server_ids")
    resource_server_id: Final = values["resource_server_id"]
    return {key: value for key, value in values.items() if key != "resource_server_id"} | (
        {"resource_server_ids": (resource_server_id,)} if resource_server_id is not None else {}
    )


def _server_scope_wire_payload(
    payload: Mapping[str, object], resource_server_ids: tuple[str, ...] | None
) -> Mapping[str, object]:
    if resource_server_ids is not None and len(resource_server_ids) != 1:
        return payload
    unscoped: Final = {key: value for key, value in payload.items() if key != "resource_server_ids"}
    if resource_server_ids is None:
        return unscoped
    return unscoped | {"resource_server_id": resource_server_ids[0]}


class _ServerScopedSealedModel(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    resource_server_ids: tuple[str, ...] | None = Field(default=None, min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _accept_legacy_server_scope(cls, payload: object) -> object:
        return _legacy_server_scope_payload(payload)

    @model_serializer(mode="wrap")
    def _serialize_server_scope(self, handler: SerializerFunctionWrapHandler) -> Mapping[str, object]:
        payload: Final = _SEALED_PAYLOAD_ADAPTER.validate_python(handler(self))
        return _server_scope_wire_payload(payload, self.resource_server_ids)


class _ConnectFlow(_ServerScopedSealedModel):
    """One in-flight authorize: the SSO user it belongs to and the client parameters
    needed to mint the code at the finish step. Sealed into the per-flow cookie. ``jti``
    makes the flow single-use at complete; ``extra="forbid"`` rejects cross-type
    confusion."""

    user_id: str = Field(min_length=1)
    client_id: str = Field(min_length=1)
    redirect_uri: str = Field(min_length=1)
    state: str
    code_challenge: str = Field(min_length=1)
    jti: str = Field(min_length=1)
    exp: int
    audience: SessionAudience | None = None
    requested_scopes: tuple[str, ...] = ()
    upstream_scopes: tuple[UpstreamScope, ...] = ()
    unresolved_resource: Literal[True] | None = None


class _GatewayAuthCode(_ServerScopedSealedModel):
    """The gateway-sealed authorization code: the user consent it represents and the
    bindings the token endpoint must verify (client, redirect URI, PKCE challenge),
    plus a ``jti`` for the single-use guard. ``extra="forbid"`` rejects cross-type
    confusion."""

    user_id: str = Field(min_length=1)
    client_id: str = Field(min_length=1)
    redirect_uri: str = Field(min_length=1)
    code_challenge: str = Field(min_length=1)
    jti: str = Field(min_length=1)
    iat: int
    exp: int
    audience: SessionAudience | None = None
    team_id: str | None = None


def is_gateway_dcr_client_id(client_id: str | None) -> bool:
    """Cheap prefix routing test so the root endpoints only enter the aggregate arm for
    clients this flow registered; every other client_id keeps today's behavior."""
    return client_id is not None and client_id.startswith(GATEWAY_DCR_CLIENT_ID_PREFIX)


def _oauth_error(status_code: int, error: str, description: str) -> JSONResponse:
    """RFC 6749 section 5.2 / RFC 7591 section 3.2.2 error body. Descriptions carry no
    token, code, or URL material so they are safe to relay to any client, and to log: without
    the log line an operator cannot tell why a client's token or registration request failed."""
    verbose_logger.warning("MCP OAuth error response: %s %s: %s", status_code, error, description)
    return JSONResponse(
        status_code=status_code,
        content={"error": error, "error_description": description},
        headers=TOKEN_NO_CACHE_HEADERS,
    )


class SessionSigning(LiteLLMBaseModel):
    """The key material a token verb mints and opens session tokens under, resolved once per
    call together with the instant it serves, so every token the call issues or checks agrees
    on ``now``."""

    model_config = ConfigDict(frozen=True)
    keys: SessionSigningKeys
    now: datetime


def resolve_session_signing(master_key: str | None, caller: str) -> SessionSigning | Response:
    """A token verb's precondition: the proxy has a master key and the session signing
    configuration validates. Either defect is an operator fault the verb answers as a 500
    (never a 4xx the client would treat as its own), logged under ``caller``."""
    if master_key is None:
        verbose_logger.error("%s rejected: no master_key configured", caller)
        return _oauth_error(500, "server_error", "the gateway has no master key configured")
    keys: Final = active_session_signing_keys(master_key)
    if isinstance(keys, SessionSigningConfigError):
        verbose_logger.error("%s rejected: %s", caller, keys.detail)
        return _oauth_error(500, "server_error", "the gateway session signing configuration is invalid")
    return SessionSigning(keys=keys, now=datetime.now(timezone.utc))


def _refresh_claim_key(jti: str) -> str:
    return f"{_USED_REFRESH_CACHE_PREFIX}{jti}"


def _refresh_family_key(family: str) -> str:
    return f"{_REVOKED_REFRESH_FAMILY_CACHE_PREFIX}{family}"


_REFRESH_CLAIM_TTL_SECONDS: Final = SESSION_REFRESH_TTL_SECONDS + _CLAIM_TTL_BUFFER_SECONDS


def _seal(prefix: str, payload: BaseModel) -> str:
    """Serialized ``exclude_none`` for the same reason session JWTs are minted that way: an
    optional claim that is unset never reaches the wire, so during a rolling deploy a blob
    sealed by a new pod without the new claim set stays byte-compatible with predating pods
    whose strict models forbid unknown keys. This holds for every sealed artifact and every
    future optional claim by construction; it requires each optional field to default to
    ``None`` so reopening restores exactly what was sealed."""
    serialized: Final = payload.model_dump_json(exclude_none=True)
    if prefix == GATEWAY_AUTH_CODE_PREFIX:
        return encrypt_bearer_token(serialized, prefix=prefix)
    return prefix + encrypt_value_helper(serialized)


_SealedModelT = TypeVar("_SealedModelT", bound=BaseModel)


def _open_sealed(value: str, prefix: str, model: type[_SealedModelT], debug_key: str) -> _SealedModelT | None:
    """Open a sealed value totally: anything that is not prefix-shaped, does not decrypt,
    or does not validate returns ``None`` for the caller to map onto an OAuth error."""
    if not value.startswith(prefix):
        return None
    decrypted: Final = (
        decrypt_bearer_token(value, prefix=prefix)
        if prefix == GATEWAY_AUTH_CODE_PREFIX
        else decrypt_value_helper(value[len(prefix) :], debug_key, return_original_value=False)
    )
    if not isinstance(decrypted, str):
        return None
    try:
        return model.model_validate_json(decrypted)
    except ValidationError:
        return None


def open_gateway_dcr_client(client_id: str) -> GatewayDcrClient | None:
    return _open_sealed(client_id, GATEWAY_DCR_CLIENT_ID_PREFIX, GatewayDcrClient, _CLIENT_RECORD_DEBUG_KEY)


def _bounded_redirect_uri_strings(raw_uris: Sequence[object]) -> tuple[str, ...] | None:
    """Return the entries as strings, or ``None`` when any entry is not a string within the length limit."""
    uris: Final = tuple(uri for uri in raw_uris if isinstance(uri, str) and len(uri) <= MAX_REDIRECT_URI_LENGTH)
    return uris if len(uris) == len(raw_uris) else None


async def register_aggregate_client(
    request: Request, request_body: Mapping[str, object], token_exchange_available: bool
) -> Response:
    """RFC 7591 dynamic registration against the gateway itself, statelessly.

    Only ``redirect_uris`` is authoritative; every client is registered as a public
    ``token_endpoint_auth_method "none"`` client regardless of what it asked for (RFC
    7591 lets the server override metadata), because the gateway never issues client
    secrets: possession of a secret would add nothing over the mandatory S256 PKCE, and a
    stateless registration has nowhere to keep one. Nothing is persisted, so open
    registration cannot be used to fill storage.

    Redirect-URI *hygiene* is not decided here: :func:`validate_redirect_uri_shape` is
    the single owner of that rule across the MCP OAuth surface, so allowlisted native
    callbacks (``cursor://``) are accepted and fragments, missing hosts, userinfo
    (``https://claude.ai@attacker.example/cb``) and backslash hosts are rejected exactly
    as they are on /authorize and /callback.

    What this endpoint does decide is its own trust policy, which is deliberately wider
    than :func:`validate_trusted_redirect_uri`'s: registration is *public*, so any https
    client may register (that is what lets a hosted MCP client register at all), and the
    controls are mandatory S256 PKCE plus the consent screen showing the client origin.
    http is confined to loopback per RFC 8252 section 7.3.
    """
    raw_uris: Final = request_body.get("redirect_uris")
    if not isinstance(raw_uris, list) or not raw_uris or len(raw_uris) > MAX_REDIRECT_URIS:
        return _oauth_error(
            400,
            "invalid_redirect_uri",
            f"redirect_uris must be a list of 1 to {MAX_REDIRECT_URIS} URIs",
        )
    uris: Final = _bounded_redirect_uri_strings(raw_uris)
    if uris is None:
        return _oauth_error(
            400,
            "invalid_redirect_uri",
            f"each redirect URI must be a string of at most {MAX_REDIRECT_URI_LENGTH} characters",
        )
    for uri in uris:
        parsed = urlparse(uri)
        try:
            if validate_redirect_uri_shape(parsed):
                continue  # allowlisted native callback, e.g. cursor://
        except HTTPException as exc:
            # The shared validator speaks HTTP; RFC 7591 registration answers with an OAuth
            # error object, so translate the shape without re-deciding the rule.
            return _oauth_error(400, "invalid_redirect_uri", str(exc.detail))
        if parsed.scheme == "https" or (parsed.scheme == "http" and is_loopback_redirect_host(parsed)):
            continue
        return _oauth_error(
            400,
            "invalid_redirect_uri",
            "each redirect URI must be https, http on a loopback host, or a registered native callback",
        )
    now: Final = datetime.now(timezone.utc)
    client_id: Final = _seal(
        GATEWAY_DCR_CLIENT_ID_PREFIX, GatewayDcrClient(redirect_uris=uris, iat=int(now.timestamp()))
    )
    if len(client_id) > MAX_CLIENT_ID_LENGTH:
        return _oauth_error(400, "invalid_client_metadata", "registered metadata is too large")
    return JSONResponse(
        status_code=201,
        content={
            "client_id": client_id,
            "client_id_issued_at": int(now.timestamp()),
            "redirect_uris": list(uris),
            "token_endpoint_auth_method": "none",
            "grant_types": list(supported_grant_types(token_exchange_available)),
            "response_types": ["code"],
        },
    )


def _flow_cookie_name(handle: str) -> str:
    return f"{CONNECT_FLOW_COOKIE_PREFIX}{handle}"


def _cookie_path_and_secure(request: Request) -> tuple[str, bool]:
    parsed: Final = urlparse(get_request_base_url(request))
    return parsed.path or "/", parsed.scheme == "https"


def _append_query_params(url: str, params: Iterable[tuple[str, str]]) -> str:
    parsed: Final = urlparse(url)
    query: Final = (*parse_qsl(parsed.query, keep_blank_values=True), *params)
    return urlunparse(parsed._replace(query=urlencode(query)))


def relative_request_url(request: Request) -> str:
    """The request's own path and query as a same-origin ``return_to`` target for the
    login round-trip; relative by construction, so it can never leave the gateway."""
    path: Final = request.url.path
    return f"{path}?{request.url.query}" if request.url.query else path


def gateway_server_scope(server_name: str) -> str | None:
    if not server_name or not all(
        ord(character) == 0x21 or 0x23 <= ord(character) <= 0x5B or 0x5D <= ord(character) <= 0x7E
        for character in server_name
    ):
        return None
    return f"{GATEWAY_SERVER_SCOPE_PREFIX}{server_name}"


def _is_aggregate_resource(request: Request, resource: str) -> bool:
    canonical: Final = canonical_resource_uri(resource)
    if canonical is None:
        return False
    base: Final = canonicalize_url_identity(get_request_base_url(request))
    return canonical in (base, f"{base}/mcp")


def _lookup_gateway_server_by_identifier(name: str) -> MCPServer | None:
    from litellm.proxy.mcp_server.mcp_server_manager import (  # noqa: PLC0415  # proxy import cycle
        global_mcp_server_manager,
    )

    return global_mcp_server_manager.get_mcp_server_by_identifier(name)


def _lookup_gateway_server_by_id(server_id: str) -> MCPServer | None:
    from litellm.proxy.mcp_server.mcp_server_manager import (  # noqa: PLC0415  # proxy import cycle
        global_mcp_server_manager,
    )

    return global_mcp_server_manager.get_mcp_server_by_id(server_id)


def _requires_vendor_credential(server: MCPServer) -> bool:
    from litellm.proxy.mcp_server.mcp_server_manager import (  # noqa: PLC0415  # proxy import cycle
        MCPServerManager,
    )

    return (
        not server.is_byok
        and server.is_gateway_managed_oauth2
        and MCPServerManager.effective_oauth2_flow(server) != "client_credentials"
    )


def _gateway_flow_server(
    name: str, lookup_server: LookupGatewayServer = _lookup_gateway_server_by_identifier
) -> MCPServer | None:
    server: Final = lookup_server(name)
    if server is None or not (server.is_gateway_managed_oauth2 or server.advertises_gateway_authorization_server):
        return None
    return server


def resolve_scoped_resource_server(
    request: Request,
    resource: str | None,
    lookup_server: LookupGatewayServer = _lookup_gateway_server_by_identifier,
) -> MCPServer | None:
    """Resolve an RFC 8707 ``resource`` value to the single gateway-owned server it
    names, or ``None`` for every other shape: absent, the aggregate resource, a foreign
    host, an unparseable value, a multi-server path, an unknown name, or any server mode the
    keyless gateway flow does not serve (whose protected-resource metadata never directs a
    client here). ``None`` means the flow stays unscoped and byte-identical to today, so a
    hostile or confused ``resource`` can never widen anything; a resolved server only ever
    NARROWS the session via the sealed scope.

    Resolution is an IDENTITY question, deliberately free of the per-IP visibility filter:
    access is enforced where it belongs (grant intersection at admission, IP checks on the
    MCP routes), while filtering here would mint an entitlement-wide UNSCOPED bearer exactly
    when the caller asked to narrow, and would let authorize-time vs token-time IP drift
    turn a matching redemption into a spurious ``invalid_target``."""
    if resource is None:
        return None
    canonical: Final = canonical_resource_uri(resource)
    if canonical is None:
        return None
    base: Final = canonicalize_url_identity(get_request_base_url(request))
    if _is_aggregate_resource(request, resource) or not canonical.startswith(f"{base}/"):
        return None
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (  # noqa: PLC0415  # proxy import cycle
        MCPRequestHandler,
    )

    names: Final = MCPRequestHandler.extract_target_server_names_from_path(canonical[len(base) :])
    if len(names) != 1:
        return None
    return _gateway_flow_server(names[0], lookup_server=lookup_server)


@dataclass(frozen=True, slots=True)
class InvalidGatewayScope:
    pass


def resolve_scoped_servers_from_scope(
    scope: str | None,
) -> tuple[MCPServer, ...] | InvalidGatewayScope | None:
    if scope is None:
        return None
    prefixed_tokens: Final = tuple(token for token in scope.split() if token.startswith(GATEWAY_SERVER_SCOPE_PREFIX))
    if not prefixed_tokens:
        return None
    server_names: Final = tuple(dict.fromkeys(token[len(GATEWAY_SERVER_SCOPE_PREFIX) :] for token in prefixed_tokens))
    if any(not name for name in server_names):
        return InvalidGatewayScope()
    resolved: Final = tuple(_gateway_flow_server(name) for name in server_names)
    if any(server is None for server in resolved):
        return InvalidGatewayScope()
    servers: Final = tuple(server for server in resolved if server is not None)
    first_by_id: Final = {server.server_id: server for server in reversed(servers)}
    return tuple(first_by_id[server_id] for server_id in dict.fromkeys(server.server_id for server in servers))


def aggregate_authorize(
    request: Request,
    client_id: str,
    redirect_uri: str,
    state: str,
    code_challenge: str | None,
    code_challenge_method: str | None,
    response_type: str | None,
    session_user_id: str | None,
    resource: str | None = None,
    scope: str | None = None,
) -> Response:
    """The aggregate authorize verb: validate the client, require S256 PKCE, interpose
    LiteLLM sign-in, and hand the browser to the connect page with the flow sealed into a
    per-flow cookie.

    A per-server RFC 8707 ``resource`` or gateway-server scope tokens on an aggregate
    request scope the flow to those servers. The scope is sealed into the flow, carried
    into the code, and bound into the session token.

    Validation failures respond directly with 400, except for an unknown gateway scope,
    which is redirected to the already-validated ``redirect_uri`` as ``invalid_scope`` per
    RFC 6749 section 4.1.2.1.
    """
    rejected: Final = _rejected_authorize_request(
        client_id, redirect_uri, state, code_challenge, code_challenge_method, response_type
    )
    if rejected is not None:
        return rejected
    resource_scoped_server: Final = resolve_scoped_resource_server(request, resource)
    scope_resolution: Final = None if resource_scoped_server is not None else resolve_scoped_servers_from_scope(scope)
    base_url: Final = get_request_base_url(request)
    if session_user_id is None:
        return _login_redirect(base_url, request)
    if isinstance(scope_resolution, InvalidGatewayScope):
        invalid_scope_location: Final = _append_query_params(
            redirect_uri,
            (
                ("error", "invalid_scope"),
                ("error_description", "unknown or unsupported MCP server scope"),
                *_state_param(state),
            ),
        )
        return RedirectResponse(invalid_scope_location, status_code=303)
    scoped_servers: Final = (resource_scoped_server,) if resource_scoped_server is not None else scope_resolution or ()
    scope_tokens: Final = tuple(token for token in (scope or "").split() if token.startswith(UPSTREAM_SCOPE_PREFIX))
    decoded_scopes: Final = tuple(decode_upstream_scope(token) for token in scope_tokens)
    if any(item is None for item in decoded_scopes):
        return _oauth_error(400, "invalid_scope", "invalid upstream permission scope")
    upstream_scopes: Final = tuple(item for item in decoded_scopes if item is not None)
    scoped_server_ids: Final = frozenset(server.server_id for server in scoped_servers)
    if scoped_server_ids and any(item.server_id not in scoped_server_ids for item in upstream_scopes):
        return _oauth_error(400, "invalid_scope", "upstream permission does not match the requested resource")
    handle: Final = secrets.token_urlsafe(24)
    flow: Final = _new_connect_flow(
        session_user_id=session_user_id,
        client_id=client_id,
        redirect_uri=redirect_uri,
        state=state,
        code_challenge=code_challenge or "",
        resource_server_ids=tuple(server.server_id for server in scoped_servers) or None,
        audience=None,
        requested_scopes=tuple((scope or "").split())
        if resource_scoped_server is not None and not upstream_scopes
        else (),
        upstream_scopes=upstream_scopes,
        unresolved_resource=True
        if resource is not None and resource_scoped_server is None and not _is_aggregate_resource(request, resource)
        else None,
    )
    connect_url: Final = _append_query_params(f"{base_url}/ui/connect/", (("connect_flow", handle),))
    response: Final = RedirectResponse(connect_url, status_code=303)
    _set_flow_cookie(response, request, handle, flow)
    return response


def _hinted_team_id(teams: tuple[ConsentTeam, ...], team_hint: str | None) -> str | None:
    if not team_hint:
        return None
    by_id: Final = tuple(team.team_id for team in teams if team.team_id == team_hint)
    by_alias: Final = tuple(team.team_id for team in teams if team.team_alias == team_hint)
    if by_id:
        return by_id[0]
    return by_alias[0] if len(by_alias) == 1 else None


async def _no_hosted_redirect_origin() -> str | None:
    return None


_MOYAI_NOT_CONNECTED: Final = "the Moyai deployment this sign-in was issued to is not connected"


MOYAI_SIGN_IN_CALLBACK_PATH: Final = "/auth/litellm/callback"


async def _connected_app_for(
    redirect_uris: Iterable[str], lookup_hosted_redirect_origin: Callable[[], Awaitable[str | None]]
) -> str | None:
    """The connected hosted app's URL when every one of ``redirect_uris`` is exactly that app's sign-in
    callback, so another deployment on the same host is not it. A sign-in does not record which
    callback it used, so a client that also lists any other address is not that app's."""
    connected: Final = (await lookup_hosted_redirect_origin() or "").rstrip("/")
    callback: Final = connected + MOYAI_SIGN_IN_CALLBACK_PATH
    exact: Final = urlparse(callback).path == urlparse(connected).path + MOYAI_SIGN_IN_CALLBACK_PATH
    return connected if _origin_only(connected) and exact and set(redirect_uris) == {callback} else None


async def native_client_authorize(
    request: Request,
    client_id: str,
    redirect_uri: str,
    state: str,
    code_challenge: str | None,
    code_challenge_method: str | None,
    response_type: str | None,
    session_user_id: str | None,
    lookup_consent_teams: LookupConsentTeams,
    lookup_teams_from_database: LookupConsentTeams,
    lookup_hosted_redirect_origin: Callable[[], Awaitable[str | None]] = _no_hosted_redirect_origin,
    team_hint: str | None = None,
) -> Response:
    """The authorize verb for a native client that named the proxy API itself as its
    RFC 8707 ``resource``: the same client, redirect, PKCE, and sign-in checks as the
    aggregate verb plus a redirect confined to loopback (the credential this grant mints is the
    user's personal proxy key, which belongs on their own machine) or to the origin
    ``lookup_hosted_redirect_origin`` answers, the one hosted app an admin connected, whose
    credential is limited to :data:`HOSTED_CLIENT_ROUTES`. Then the consent page rendered right here (no
    connect-page interlude, since there is no per-server vaulting to do) with the flow sealed
    into the per-flow cookie and its handle carried only in the form, never in a URL. Connecting
    that hosted app was the admin's approval of its sign-in callback, so a user returning to exactly
    that callback is not asked again: they go straight back, or first pick a team when they have several.
    Nobody reviews a team picked that way, so those teams are read from the database row the minter
    re-checks instead of the cached user."""
    rejected: Final = _rejected_authorize_request(
        client_id, redirect_uri, state, code_challenge, code_challenge_method, response_type
    )
    if rejected is not None:
        return rejected
    base_url: Final = get_request_base_url(request)
    if session_user_id is None:
        return _login_redirect(base_url, request)
    hosted: Final = not is_loopback_redirect_host(urlparse(redirect_uri))
    if hosted and await _connected_app_for((redirect_uri,), lookup_hosted_redirect_origin) is None:
        return _oauth_error(
            400,
            "invalid_request",
            "a proxy-API grant may only redirect to a loopback address or the Moyai deployment an admin connected",
        )
    teams: Final = await (lookup_teams_from_database if hosted else lookup_consent_teams)(session_user_id)
    if not isinstance(teams, tuple):
        return _consent_lookup_failure_response(teams)
    flow: Final = _new_connect_flow(
        session_user_id=session_user_id,
        client_id=client_id,
        redirect_uri=redirect_uri,
        state=state,
        code_challenge=code_challenge or "",
        resource_server_ids=None,
        audience=PROXY_API_AUDIENCE,
    )
    if hosted and len(teams) <= 1:
        team_id: Final = teams[0].team_id if teams else None
        return _approved_flow_response(flow, "redirect", team_id, datetime.now(timezone.utc))
    handle: Final = secrets.token_urlsafe(24)
    page: Final = render_native_client_consent_page(
        client_origin=_origin_only(redirect_uri),
        user_id=session_user_id,
        teams=tuple((team.team_id, team.team_alias or team.team_id) for team in teams),
        flow_handle=handle,
        complete_url=f"{base_url}/authorize/complete",
        team_choice_only=hosted,
        selected_team_id=_hinted_team_id(teams, team_hint),
    )
    response: Final = HTMLResponse(page, headers=_CONSENT_PAGE_HEADERS)
    _set_flow_cookie(response, request, handle, flow)
    return response


_CONSENT_PAGE_HEADERS: Final = MappingProxyType(
    {
        **TOKEN_NO_CACHE_HEADERS,
        "X-Frame-Options": "DENY",
        "Content-Security-Policy": "frame-ancestors 'none'",
    }
)

NATIVE_CLIENT_AUTH_CONTRACT_VERSION: Final = 1
"""The version a native client checks before trusting the rest of the discovery document.
Bump it only when an existing field changes meaning or goes away; adding fields is free."""


class NativeClientAuthContract(TypedDict):
    contract_version: ReadOnly[int]
    issuer: ReadOnly[str]
    authorization_endpoint: ReadOnly[str]
    token_endpoint: ReadOnly[str]
    registration_endpoint: ReadOnly[str]
    revocation_endpoint: ReadOnly[str]
    resource: ReadOnly[str]
    response_types_supported: ReadOnly[tuple[str, ...]]
    grant_types_supported: ReadOnly[tuple[str, ...]]
    code_challenge_methods_supported: ReadOnly[tuple[str, ...]]
    token_endpoint_auth_methods_supported: ReadOnly[tuple[str, ...]]
    revocation_endpoint_auth_methods_supported: ReadOnly[tuple[str, ...]]
    dpop_signing_alg_values_supported: ReadOnly[tuple[str, ...]]


def native_client_auth_contract(
    request: Request, token_exchange_available: bool, jwt_bearer_available: bool = False
) -> NativeClientAuthContract:
    """The versioned discovery document at ``/.well-known/litellm-cli-auth``: everything a
    native client (in any language) needs to run the sign-in without reading LiteLLM
    source. ``resource`` is the exact value to send as the RFC 8707 ``resource`` parameter
    on authorize and token requests so the grant is issued for the proxy API."""
    base_url: Final = get_request_base_url(request)
    contract: Final[NativeClientAuthContract] = {
        "contract_version": NATIVE_CLIENT_AUTH_CONTRACT_VERSION,
        "issuer": base_url,
        "authorization_endpoint": f"{base_url}/authorize",
        "token_endpoint": f"{base_url}/token",
        "registration_endpoint": f"{base_url}/register",
        "revocation_endpoint": f"{base_url}/revoke",
        "resource": base_url,
        "response_types_supported": ("code",),
        "grant_types_supported": supported_grant_types(token_exchange_available, jwt_bearer_available),
        "code_challenge_methods_supported": ("S256",),
        "token_endpoint_auth_methods_supported": ("none",),
        "revocation_endpoint_auth_methods_supported": ("none",),
        "dpop_signing_alg_values_supported": (DPOP_ALGORITHM,),
    }
    return contract


def is_proxy_api_resource(request: Request, resource: str | None) -> bool:
    """True when the RFC 8707 ``resource`` names the proxy itself (its base URL), which is
    how a native client asks for the proxy-API audience rather than an MCP session."""
    if resource is None:
        return False
    canonical: Final = canonical_resource_uri(resource)
    return canonical is not None and canonical == canonicalize_url_identity(get_request_base_url(request))


def _rejected_authorize_request(
    client_id: str,
    redirect_uri: str,
    state: str,
    code_challenge: str | None,
    code_challenge_method: str | None,
    response_type: str | None,
) -> Response | None:
    client: Final = open_gateway_dcr_client(client_id)
    if client is None:
        return _oauth_error(400, "invalid_client", "unknown or malformed client_id")
    if redirect_uri not in client.redirect_uris:
        return _oauth_error(400, "invalid_request", "redirect_uri is not registered for this client")
    if response_type != "code":
        return _oauth_error(400, "unsupported_response_type", "response_type must be 'code'")
    if not code_challenge or code_challenge_method != "S256":
        return _oauth_error(
            400,
            "invalid_request",
            "PKCE is required: send code_challenge with code_challenge_method=S256",
        )
    if len(state) > MAX_STATE_LENGTH:
        return _oauth_error(400, "invalid_request", f"state must be at most {MAX_STATE_LENGTH} characters")
    return None


def _login_redirect(base_url: str, request: Request) -> Response:
    return_to: Final = urlencode((("return_to", relative_request_url(request)),))
    return RedirectResponse(f"{base_url}/sso/key/generate?{return_to}", status_code=303)


def _new_connect_flow(
    session_user_id: str,
    client_id: str,
    redirect_uri: str,
    state: str,
    code_challenge: str,
    resource_server_ids: tuple[str, ...] | None,
    audience: SessionAudience | None,
    requested_scopes: tuple[str, ...] = (),
    upstream_scopes: tuple[UpstreamScope, ...] = (),
    unresolved_resource: Literal[True] | None = None,
) -> _ConnectFlow:
    now: Final = datetime.now(timezone.utc)
    return _ConnectFlow(
        user_id=session_user_id,
        client_id=client_id,
        redirect_uri=redirect_uri,
        state=state,
        code_challenge=code_challenge,
        jti=secrets.token_urlsafe(24),
        exp=int(now.timestamp()) + CONNECT_FLOW_TTL_SECONDS,
        resource_server_ids=resource_server_ids,
        audience=audience,
        requested_scopes=requested_scopes,
        upstream_scopes=upstream_scopes,
        unresolved_resource=unresolved_resource,
    )


def _set_flow_cookie(response: Response, request: Request, handle: str, flow: _ConnectFlow) -> None:
    path, secure = _cookie_path_and_secure(request)
    response.set_cookie(
        key=_flow_cookie_name(handle),
        value=_seal(_UNPREFIXED, flow),
        max_age=CONNECT_FLOW_TTL_SECONDS,
        path=path,
        secure=secure,
        httponly=True,
        samesite="lax",
    )


def _consent_lookup_failure_response(failure: ReloadUserFailure) -> Response:
    match failure:
        case "unavailable":
            return _oauth_error(503, "temporarily_unavailable", _DB_UNAVAILABLE_DESCRIPTION)
        case "faulted":
            return _oauth_error(503, "temporarily_unavailable", _DB_FAULTED_DESCRIPTION)
        case "unresolvable":
            return _oauth_error(500, "server_error", "the gateway is not configured to resolve users")
        case "no_active_key":
            return _oauth_error(403, "access_denied", "the signed-in user is not active")
        case _:
            assert_never(failure)


def _origin_only(url: str) -> str:
    """Scheme+host for display on the connect page; never the full redirect URI, whose
    path or query could carry values that do not belong in a page URL or logs."""
    parsed: Final = urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc}" if parsed.netloc else ""


def _open_flow_for(
    request: Request, flow_handle: str, session_user_id: str | None, now: datetime
) -> _ConnectFlow | Response:
    sealed_flow: Final = request.cookies.get(_flow_cookie_name(flow_handle))
    if sealed_flow is None:
        return _oauth_error(400, "invalid_request", "unknown or expired connect flow")
    flow: Final = _open_sealed(sealed_flow, _UNPREFIXED, _ConnectFlow, _CONNECT_FLOW_DEBUG_KEY)
    if flow is None or now.timestamp() >= flow.exp:
        return _oauth_error(400, "invalid_request", "unknown or expired connect flow")
    if session_user_id is None:
        return _oauth_error(401, "login_required", "sign in to LiteLLM to finish connecting")
    if session_user_id != flow.user_id:
        return _oauth_error(403, "access_denied", "the signed-in user does not match this connect flow")
    return flow


@catalog_operation(global_manager)
async def _flow_target(
    user_id: str, server_id: str | None, lookup_server_reachability: LookupServerReachability
) -> tuple[Literal["unscoped", "interactive", "m2m", "stale"], MCPServer | None]:
    if server_id is None:
        return "unscoped", None
    from litellm.proxy.mcp_server.mcp_server_manager import (  # noqa: PLC0415  # import cycle
        MCPServerManager,
        global_mcp_server_manager,
    )

    server: Final = global_mcp_server_manager.get_mcp_server_by_id(server_id)
    if (
        server is None
        or not (server.is_gateway_managed_oauth2 or server.advertises_gateway_authorization_server)
        or not await lookup_server_reachability(user_id, server.server_id)
    ):
        return "stale", None
    state: Final = (
        "interactive"
        if server.is_gateway_managed_oauth2 and MCPServerManager.effective_oauth2_flow(server) != "client_credentials"
        else "m2m"
    )
    return state, server


class ConnectFlowServer(TypedDict):
    server_id: ReadOnly[str]
    server_name: ReadOnly[str]
    connected: ReadOnly[bool]


class ConnectFlowDescription(TypedDict):
    """What the connect page is allowed to know about one in-flight flow."""

    state: ReadOnly[Literal["unscoped", "interactive", "m2m", "multi", "stale"]]
    client_origin: ReadOnly[str]
    server_id: ReadOnly[str | None]
    server_name: ReadOnly[str | None]
    connected: ReadOnly[bool | None]
    servers: ReadOnly[Sequence[ConnectFlowServer] | None]
    requested_scopes: NotRequired[ReadOnly[tuple[str, ...]]]
    selectable: NotRequired[ReadOnly[Literal[False]]]
    required_server_ids: NotRequired[ReadOnly[tuple[str, ...]]]


async def _describe_connect_flow_server(
    user_id: str,
    server: MCPServer,
    interactive: bool,
    lookup_vendor_credential: LookupVendorCredential,
) -> ConnectFlowServer | Response:
    credential: Final = await lookup_vendor_credential(user_id, server) if interactive else "present"
    if credential == "unavailable":
        return _oauth_error(503, "temporarily_unavailable", _DB_UNAVAILABLE_DESCRIPTION)
    return {
        "server_id": server.server_id,
        "server_name": server.server_name or server.alias or server.name,
        "connected": credential == "present",
    }


def _unscoped_or_stale_description(flow: _ConnectFlow, state: Literal["unscoped", "stale"]) -> ConnectFlowDescription:
    return {
        "state": state,
        "client_origin": _origin_only(flow.redirect_uri),
        "server_id": None,
        "server_name": None,
        "connected": None,
        "servers": None,
    }


async def _describe_multi_server_flow(
    flow: _ConnectFlow,
    server_ids: tuple[str, ...],
    lookup_vendor_credential: LookupVendorCredential,
    lookup_server_reachability: LookupServerReachability,
) -> ConnectFlowDescription | Response:
    targets: Final = tuple(
        [await _flow_target(flow.user_id, server_id, lookup_server_reachability) for server_id in server_ids]
    )
    if any(server is None for _, server in targets):
        return _unscoped_or_stale_description(flow, "stale")
    described: Final = tuple(
        [
            await _describe_connect_flow_server(flow.user_id, server, state == "interactive", lookup_vendor_credential)
            for state, server in targets
            if server is not None
        ]
    )
    unavailable: Final = next((item for item in described if isinstance(item, Response)), None)
    if unavailable is not None:
        return unavailable
    return {
        "state": "multi",
        "client_origin": _origin_only(flow.redirect_uri),
        "server_id": None,
        "server_name": None,
        "connected": None,
        "servers": [item for item in described if not isinstance(item, Response)],
    }


async def _describe_opened_flow(
    flow: _ConnectFlow,
    lookup_vendor_credential: LookupVendorCredential,
    lookup_server_reachability: LookupServerReachability,
) -> ConnectFlowDescription | Response:
    if flow.upstream_scopes:
        return await _describe_upstream_scope_flow(flow, lookup_vendor_credential, lookup_server_reachability)
    server_ids: Final = flow.resource_server_ids or ()
    if len(server_ids) > 1:
        return await _describe_multi_server_flow(flow, server_ids, lookup_vendor_credential, lookup_server_reachability)
    state, server = await _flow_target(flow.user_id, next(iter(server_ids), None), lookup_server_reachability)
    if state == "interactive" and server is not None:
        return await _describe_interactive_target(flow, server, flow.requested_scopes, lookup_vendor_credential)
    described: Final[ConnectFlowDescription] = {
        "state": state,
        "client_origin": _origin_only(flow.redirect_uri),
        "server_id": None if server is None else server.server_id,
        "server_name": None if server is None else (server.server_name or server.alias or server.name),
        "connected": state == "m2m" or None,
        "servers": None,
    }
    return described


async def _describe_interactive_target(
    flow: _ConnectFlow,
    server: MCPServer,
    scopes: tuple[str, ...],
    lookup_vendor_credential: LookupVendorCredential,
) -> ConnectFlowDescription | Response:
    credential: Final = await lookup_vendor_credential(flow.user_id, server)
    if credential == "unavailable":
        return _oauth_error(503, "temporarily_unavailable", _DB_UNAVAILABLE_DESCRIPTION)
    described: Final[ConnectFlowDescription] = {
        "state": "interactive",
        "client_origin": _origin_only(flow.redirect_uri),
        "server_id": server.server_id,
        "server_name": server.server_name or server.alias or server.name,
        "connected": credential == "present",
        "servers": None,
    }
    return {**described, "requested_scopes": scopes} if scopes else described


async def _describe_upstream_scope_flow(
    flow: _ConnectFlow,
    lookup_vendor_credential: LookupVendorCredential,
    lookup_server_reachability: LookupServerReachability,
) -> ConnectFlowDescription | Response:
    server_ids: Final = tuple(dict.fromkeys(item.server_id for item in flow.upstream_scopes))
    targets: Final = tuple(
        [await _flow_target(flow.user_id, server_id, lookup_server_reachability) for server_id in server_ids]
    )
    if any(state != "interactive" or server is None for state, server in targets):
        return _oauth_error(400, "invalid_scope", "an upstream permission target is unavailable")
    descriptions: Final = tuple(
        [
            await _describe_interactive_target(
                flow,
                server,
                tuple(
                    dict.fromkeys(
                        item.permission for item in flow.upstream_scopes if item.server_id == server.server_id
                    )
                ),
                lookup_vendor_credential,
            )
            for _, server in targets
            if server is not None
        ]
    )
    for description in descriptions:
        if isinstance(description, Response) or not description["connected"]:
            return description
    sealed: Final = flow.resource_server_ids
    if sealed is None:
        return _unscoped_or_stale_description(flow, "unscoped")
    if len(sealed) > 1:
        return await _describe_multi_server_flow(flow, sealed, lookup_vendor_credential, lookup_server_reachability)
    return descriptions[0]


def _with_selection_limits(flow: _ConnectFlow, described: ConnectFlowDescription) -> ConnectFlowDescription:
    if flow.unresolved_resource:
        unselectable: Final[ConnectFlowDescription] = {**described, "selectable": False}
        return unselectable
    if not flow.upstream_scopes:
        return described
    required: Final = tuple(dict.fromkeys(item.server_id for item in flow.upstream_scopes))
    with_required: Final[ConnectFlowDescription] = {**described, "required_server_ids": required}
    return with_required


async def describe_connect_flow(
    request: Request,
    flow_handle: str,
    session_user_id: str | None,
    lookup_vendor_credential: LookupVendorCredential,
    lookup_server_reachability: LookupServerReachability,
) -> Response:
    opened: Final = _open_flow_for(request, flow_handle, session_user_id, datetime.now(timezone.utc))
    if isinstance(opened, Response):
        return opened
    described: Final = await _describe_opened_flow(opened, lookup_vendor_credential, lookup_server_reachability)
    return (
        described
        if isinstance(described, Response)
        else JSONResponse(content=_with_selection_limits(opened, described), headers=TOKEN_NO_CACHE_HEADERS)
    )


async def complete_connect_flow(
    request: Request,
    flow_handle: str,
    session_user_id: str | None,
    cache: DualCache,
    delivery: str | None = None,
    team_id: str | None = None,
    decision: str | None = None,
    lookup_vendor_credential: LookupVendorCredential = _unavailable_vendor_credential,
    lookup_server_reachability: LookupServerReachability = _unreachable_server,
    selected_server_ids: Sequence[str] = (),
    master_key: str | None = None,
) -> Response:
    """Mint the code only after a deliberate POST by the sealed user.

    A scoped flow additionally requires its sealed server to have a live vendor credential
    before a code can be minted. The check happens before the single-use claim, so a
    premature submit can be retried after authorization; denial deliberately bypasses it.
    """
    if delivery not in (None, "redirect", "manual"):
        return _oauth_error(400, "invalid_request", "delivery must be 'redirect' or 'manual'")
    if decision not in (None, "approve", "deny"):
        return _oauth_error(400, "invalid_request", "decision must be 'approve' or 'deny'")
    now: Final = datetime.now(timezone.utc)
    opened: Final = _open_flow_for(request, flow_handle, session_user_id, now)
    if isinstance(opened, Response):
        return opened
    if decision != "deny":
        described: Final = await _describe_opened_flow(opened, lookup_vendor_credential, lookup_server_reachability)
        if isinstance(described, Response):
            return described
        if described["state"] == "stale":
            return _oauth_error(400, "invalid_request", "the requested MCP server is no longer available")
        if described["state"] == "multi" and not all(server["connected"] for server in described["servers"] or ()):
            return _oauth_error(400, "invalid_request", "authorize the requested MCP server before finishing")
        if described["connected"] is False:
            return _oauth_error(400, "invalid_request", "authorize the requested MCP server before finishing")
    narrowed: Final = (
        opened
        if decision == "deny"
        else await _narrowed_to_selection(opened, selected_server_ids, lookup_server_reachability, master_key)
    )
    if isinstance(narrowed, Response):
        return narrowed
    flow_refusal: Final = _claim_refusal(
        await _SingleUseGuard(cache).claim(
            f"{_USED_FLOW_CACHE_PREFIX}{opened.jti}", CONNECT_FLOW_TTL_SECONDS + _CLAIM_TTL_BUFFER_SECONDS
        ),
        replayed=lambda: _oauth_error(
            400, "invalid_request", "this connect flow was already completed; restart the connection"
        ),
    )
    if flow_refusal is not None:
        return flow_refusal
    response: Final = (
        _denied_flow_response(narrowed)
        if decision == "deny"
        else _approved_flow_response(narrowed, delivery, team_id, now)
    )
    path, secure = _cookie_path_and_secure(request)
    response.delete_cookie(key=_flow_cookie_name(flow_handle), path=path, secure=secure, httponly=True, samesite="lax")
    return response


async def _narrowed_to_selection(
    flow: _ConnectFlow,
    selected_server_ids: Sequence[str],
    lookup_server_reachability: LookupServerReachability,
    master_key: str | None,
) -> _ConnectFlow | Response:
    if (
        not any(server_id.strip() for server_id in selected_server_ids)
        or flow.resource_server_ids is not None
        or flow.audience is not None
        or flow.unresolved_resource
    ):
        return flow
    from litellm.proxy.mcp_server.mcp_server_manager import (  # noqa: PLC0415  # import cycle
        global_mcp_server_manager,
    )

    listed_ids: Final = frozenset(server.server_id for server in global_mcp_server_manager.get_registry().values())
    known_ids: Final = tuple(dict.fromkeys(server_id for server_id in selected_server_ids if server_id in listed_ids))
    if not known_ids:
        return _oauth_error(400, "invalid_request", "the requested MCP server is no longer available")
    reachable_ids: Final = tuple(
        [server_id for server_id in known_ids if await lookup_server_reachability(flow.user_id, server_id)]
    )
    if not reachable_ids:
        return _oauth_error(400, "invalid_request", "you do not have access to the requested MCP server")
    upstream_ids: Final = tuple(item.server_id for item in flow.upstream_scopes)
    granted: Final = tuple(dict.fromkeys((*upstream_ids, *reachable_ids)))
    if not _session_tokens_fit(flow, granted, master_key):
        return _oauth_error(
            400, "invalid_request", "too many MCP servers are turned on for one connection, turn some off and try again"
        )
    return flow.model_copy(update={"resource_server_ids": granted})


def _session_tokens_fit(flow: _ConnectFlow, server_ids: tuple[str, ...], master_key: str | None) -> bool:
    """A grant that cannot be minted would fail at /token after the code is spent."""
    keys: Final = None if master_key is None else active_session_signing_keys(master_key)
    if not isinstance(keys, SessionSigningKeys):
        return True
    principal: Final = SessionPrincipal(user_id=flow.user_id, client_id=flow.client_id, resource_server_ids=server_ids)
    now: Final = datetime.now(timezone.utc)
    access: Final = mint_session_token(principal, keys, now)
    rotated_refresh: Final = mint_session_refresh_token(principal, keys, now, family=secrets.token_urlsafe(16))
    return isinstance(access, MintedSessionToken) and isinstance(rotated_refresh, MintedSessionToken)


def _state_param(state: str) -> tuple[tuple[str, str], ...]:
    return (("state", state),) if state else ()


def _denied_flow_response(flow: _ConnectFlow) -> Response:
    params: Final = (("error", "access_denied"), *_state_param(flow.state))
    return RedirectResponse(_append_query_params(flow.redirect_uri, params), status_code=303)


def _approved_flow_response(flow: _ConnectFlow, delivery: str | None, team_id: str | None, now: datetime) -> Response:
    manual_delivery: Final = delivery == "manual" and is_loopback_redirect_host(urlparse(flow.redirect_uri))
    code_ttl: Final = MANUAL_DELIVERY_AUTH_CODE_TTL_SECONDS if manual_delivery else GATEWAY_AUTH_CODE_TTL_SECONDS
    code: Final = _seal(
        GATEWAY_AUTH_CODE_PREFIX,
        _GatewayAuthCode(
            user_id=flow.user_id,
            client_id=flow.client_id,
            redirect_uri=flow.redirect_uri,
            code_challenge=flow.code_challenge,
            jti=secrets.token_urlsafe(24),
            iat=int(now.timestamp()),
            exp=int(now.timestamp()) + code_ttl,
            resource_server_ids=flow.resource_server_ids,
            audience=flow.audience,
            team_id=(team_id or None) if flow.audience == PROXY_API_AUDIENCE else None,
        ),
    )
    callback_url: Final = _append_query_params(flow.redirect_uri, (("code", code), *_state_param(flow.state)))
    if manual_delivery:
        return _manual_delivery_response(callback_url)
    return RedirectResponse(callback_url, status_code=303, headers=TOKEN_NO_CACHE_HEADERS)


def _manual_delivery_response(callback_url: str) -> Response:
    """The manual code-delivery page: the callback URL the 303 would have followed,
    rendered for the user to carry to the machine the client actually runs on (paste into
    the client's prompt, or fetch with curl from that machine's terminal). Served
    no-store because the body holds a live single-use code, and the URL is HTML-escaped
    because it is client-influenced. The page renders the URL as data only, never as a
    ready-to-paste shell command: no single quoting of an attacker-influenced string is
    correct across POSIX shells, cmd.exe, and PowerShell (cmd.exe ignores single quotes
    and percent-expands inside double quotes), so any command string this page suggested
    would be wrong for some shell the user might paste it into."""
    safe_url: Final = html.escape(callback_url, quote=True)
    minutes: Final = MANUAL_DELIVERY_AUTH_CODE_TTL_SECONDS // 60
    body: Final = (
        "<html><head><title>Finish connecting</title></head><body>"
        "<h2>Almost done</h2>"
        "<p>Your MCP client runs on a different machine, so this browser cannot deliver the"
        " authorization code to it. On the machine where the client runs, paste this URL into"
        " the client's prompt (Claude Code accepts the pasted callback URL), or pass it as the"
        " quoted argument of a curl command from that machine's terminal:</p>"
        f'<p><input type="text" value="{safe_url}" readonly size="100" onclick="this.select()"></p>'
        f"<p>The code is single-use and expires in {minutes} minutes. You can close this window"
        " once the client confirms it is connected.</p>"
        "</body></html>"
    )
    return HTMLResponse(body, headers=TOKEN_NO_CACHE_HEADERS)


def _pkce_verifier_matches(code_verifier: str, code_challenge: str) -> bool:
    """RFC 7636 S256 verification, total over hostile input. The comparison is over bytes
    so a non-ASCII ``code_challenge`` (which reaches here unvalidated from the client's
    authorize request) simply fails to match instead of raising ``TypeError`` the way
    ``hmac.compare_digest`` does on two ``str`` with non-ASCII content. The verifier is
    ASCII per spec; a compliant client's challenge is base64url and matches."""
    digest: Final = hashlib.sha256(code_verifier.encode("ascii", "replace")).digest()
    computed: Final = urlsafe_b64encode(digest).rstrip(b"=")
    return hmac.compare_digest(computed, code_challenge.encode("utf-8"))


ClaimOutcome = Literal["first", "replayed", "unavailable"]

_CLAIM_UNAVAILABLE_DESCRIPTION: Final = "the single-use record is unavailable right now; try again shortly"


def _claim_refusal(outcome: ClaimOutcome, replayed: Callable[[], Response]) -> Response | None:
    """A claim that is not the first caller's is refused, but the two reasons must stay apart on the
    wire: a replay is the grant's own 4xx, while a shared backend that could not record the claim is
    a 503 (RFC 7009 section 2.2.1, RFC 6749 section 5.2 ``temporarily_unavailable``), so the client
    keeps the still-valid token and retries instead of being told it was already used. ``replayed``
    is a thunk so the error body (and its log) is built only when a replay actually happened."""
    match outcome:
        case "first":
            return None
        case "replayed":
            return replayed()
        case "unavailable":
            return _oauth_error(503, "temporarily_unavailable", _CLAIM_UNAVAILABLE_DESCRIPTION)
        case _:
            assert_never(outcome)


class _SingleUseGuard:
    """Atomic single-use claim for a one-time id (an auth-code, connect-flow ``jti``, or refresh-token
    ``jti``) over the injected proxy cache.

    Uses an atomic increment rather than a get-then-set: two concurrent redemptions of the same id
    cannot both observe "unused", because exactly one increment returns 1. The claim IS the gate, so it
    fails closed. Crucially, the increment must be recorded in a backend SHARED across replicas, or the
    single-use property is per-worker only (each replica's in-memory counter returns 1, so a captured
    id replays through a different worker):

    - When a Redis backend is configured it is the SOLE authority: the claim goes straight to Redis
      (``INCR`` is atomic across replicas), and any Redis fault fails the claim CLOSED — it never falls
      back to the per-worker in-memory count (``DualCache.async_increment_cache`` does fall back, which
      is exactly the replay window this avoids).
    - With no Redis configured (single-replica) the in-memory increment is authoritative within the one
      process. A multi-worker deployment must run Redis for the guarantee to hold across workers.

    The id's own TTL is the outer bound. For the auth code, PKCE binding is the primary defense against
    interception; this makes the RFC 6749 4.1.2 single-use property reliable on top of it."""

    def __init__(self, cache: DualCache) -> None:
        self._cache = cache

    @with_service_target(_DCR_CLAIMS_TARGET)
    async def claim(self, key: str, ttl_seconds: int) -> ClaimOutcome:
        """Atomically claim ``key``. ``"first"`` iff this caller is the first (increment to 1),
        ``"replayed"`` on a replay (>1), and ``"unavailable"`` when the claim could not be recorded in
        the shared backend, which every caller treats as a refusal (fail closed)."""
        from litellm.proxy.proxy_server import redis_usage_cache  # noqa: PLC0415  # circular import at module load

        # Resolve the shared authority HERE rather than trusting the injected cache: callers pass
        # mcp_state_cache, which only carries a redis_cache when enable_redis_auth_cache is set
        # (off by default), so a guard that read its injected cache silently degraded every claim to
        # a per-worker count on a stock multi-worker deployment. redis_usage_cache is the store the
        # proxy already treats as cross-worker, so no call site can wire the guarantee away.
        redis_cache: Final = redis_usage_cache or getattr(self._cache, "redis_cache", None)
        if redis_cache is not None:
            # Shared, atomic authority for multi-replica deployments. Claim ONLY against Redis and fail
            # CLOSED on any Redis fault (async_increment re-raises) rather than fall back to the
            # per-worker in-memory count, which would let each replica observe count==1 and replay the id.
            try:
                count = await redis_cache.async_increment(key, 1, ttl=ttl_seconds)
            except Exception as e:  # noqa: BLE001  # ANY Redis fault fails the single-use claim closed
                verbose_logger.warning(
                    "mcp gateway single-use claim: shared cache backend unavailable, failing closed: %s", e
                )
                return "unavailable"
            return "first" if count == 1 else "replayed"
        # No shared backend configured (single-replica): the in-memory increment is authoritative.
        count = await self._cache.async_increment_cache(key, 1, ttl=ttl_seconds, local_only=True)
        return "first" if count == 1 else "replayed"

    @with_service_target(_DCR_CLAIMS_TARGET)
    async def peek(self, key: str) -> Literal["unclaimed", "claimed", "unavailable"]:
        """Read-only view of a single-use marker, resolved against the same shared authority as
        :meth:`claim` so introspection observes exactly the record redemption and revocation wrote.
        A backend fault is ``"unavailable"`` (fail closed) rather than a guess either way, which is why
        the read goes to the Redis client itself: the cache wrapper's ``async_get_cache`` turns a fault
        into ``None``, and ``None`` here would pass as unclaimed. The key is namespaced exactly as the
        wrapper namespaces every write, or a ``namespace`` configured under ``coordination_redis`` or
        ``cache_params`` would hide the marker."""
        from litellm.proxy.proxy_server import redis_usage_cache  # noqa: PLC0415  # circular import at module load

        redis_cache: Final = redis_usage_cache or getattr(self._cache, "redis_cache", None)
        if redis_cache is not None:
            try:
                value = await redis_cache.init_async_client().get(redis_cache.check_and_fix_namespace(key=key))
            except Exception as e:  # noqa: BLE001  # ANY Redis fault fails the read closed
                verbose_logger.warning("mcp gateway single-use peek: shared cache backend unavailable: %s", e)
                return "unavailable"
            return "unclaimed" if value is None else "claimed"
        local: Final = await self._cache.async_get_cache(key, local_only=True)
        return "unclaimed" if local is None else "claimed"


async def _family_refusal(guard: _SingleUseGuard, family: str | None) -> Response | None:
    """A refresh token whose rotation chain a revocation ended is refused before anything is
    minted; a backend that cannot say answers 503."""
    if family is None:
        return None
    peeked: Final = await guard.peek(_refresh_family_key(family))
    match peeked:
        case "unclaimed":
            return None
        case "claimed":
            return _oauth_error(400, "invalid_grant", _REFRESH_FAMILY_REVOKED_DESCRIPTION)
        case "unavailable":
            return _oauth_error(503, "temporarily_unavailable", _CLAIM_UNAVAILABLE_DESCRIPTION)
        case _:
            assert_never(peeked)


def _session_token_pair(
    principal: SessionPrincipal, keys: SessionSigningKeys, now: datetime, family: str | None
) -> Response:
    access: Final = mint_session_token(principal, keys, now)
    refresh: Final = mint_session_refresh_token(principal, keys, now, family=family)
    if not isinstance(access, MintedSessionToken) or not isinstance(refresh, MintedSessionToken):
        return _oauth_error(500, "server_error", "failed to mint the session credential")
    return JSONResponse(
        status_code=200,
        content={
            "access_token": access.token.get_secret_value(),
            "token_type": "Bearer",
            "expires_in": int((access.expires_at - now).total_seconds()),
            "refresh_token": refresh.token.get_secret_value(),
        },
        headers=TOKEN_NO_CACHE_HEADERS,
    )


class _ProxyCredentialTokenResponse(TypedDict):
    access_token: ReadOnly[str]
    token_type: ReadOnly[Literal["Bearer", "DPoP"]]
    expires_in: ReadOnly[int]
    refresh_token: NotRequired[ReadOnly[str]]
    user_id: ReadOnly[str]
    team_id: ReadOnly[str | None]
    user_role: ReadOnly[str | None]
    user_email: NotRequired[ReadOnly[str | None]]
    user_alias: NotRequired[ReadOnly[str | None]]
    issued_token_type: NotRequired[ReadOnly[_IssuedTokenType]]
    scope: NotRequired[ReadOnly[str]]
    agent_id: NotRequired[ReadOnly[str]]


def proxy_credential_response(
    minted: MintedProxyCredential,
    principal: SessionPrincipal,
    signing: SessionSigning,
    issued_token_type: _IssuedTokenType | None = None,
    family: str | None = None,
    scope: str | None = None,
) -> Response:
    """The proxy-API token response: the access token is the very credential ``lite
    login`` stores (accepted on every proxy route with user and team attribution), and
    the refresh token is a gateway-sealed rotating token bound to the team the credential
    was minted for, so a renewal keeps the team the user consented to, and to the rotation
    chain (``family``) the presented token belonged to. ``user_role`` is the role the credential
    carries, so an application that signs people in here can follow it, and ``user_email`` and
    ``user_alias`` are the email and name the proxy stores for the user, for that application to show
    who signed in; the proxy does not verify either. A token exchange also states
    ``issued_token_type``, which RFC 8693 section 2.2.1 requires."""
    bound_principal: Final = principal.model_copy(update=MappingProxyType({"team_id": minted.team_id}))
    refresh: Final = mint_session_refresh_token(bound_principal, signing.keys, signing.now, family=family)
    if not isinstance(refresh, MintedSessionToken):
        return _oauth_error(500, "server_error", "failed to mint the session credential")
    renewable: Final[_ProxyCredentialTokenResponse] = {
        "access_token": minted.key,
        "token_type": "Bearer" if principal.dpop_jkt is None else "DPoP",
        "expires_in": minted.expires_in,
        "refresh_token": refresh.token.get_secret_value(),
        "user_id": minted.user_id,
        "team_id": minted.team_id,
        "user_role": minted.user_role,
        "user_email": minted.user_email,
        "user_alias": minted.user_alias,
    }
    credential: Final[_ProxyCredentialTokenResponse] = renewable if scope is None else {**renewable, "scope": scope}
    if issued_token_type is None:
        return JSONResponse(status_code=200, content=credential, headers=TOKEN_NO_CACHE_HEADERS)
    exchanged: Final[_ProxyCredentialTokenResponse] = {**credential, "issued_token_type": issued_token_type}
    return JSONResponse(status_code=200, content=exchanged, headers=TOKEN_NO_CACHE_HEADERS)


def assertion_credential_response(
    minted: MintedProxyCredential, scope: str | None, agent: AgentStamp | None = None
) -> Response:
    """The proxy-API token response for an assertion grant: the same access token, with the
    scope the assertion carried, the agent it was stamped for, and no refresh token. It leaves out
    the user's email and name: the requesting app has them from its identity provider, and a
    credential narrowed to a scope could not read them from the proxy."""
    unscoped: Final[_ProxyCredentialTokenResponse] = {
        "access_token": minted.key,
        "token_type": "Bearer",
        "expires_in": minted.expires_in,
        "user_id": minted.user_id,
        "team_id": minted.team_id,
        "user_role": minted.user_role,
    }
    scoped: Final[_ProxyCredentialTokenResponse] = unscoped if scope is None else {**unscoped, "scope": scope}
    credential: Final[_ProxyCredentialTokenResponse] = (
        scoped if agent is None else {**scoped, "agent_id": agent.agent_id}
    )
    return JSONResponse(status_code=200, content=credential, headers=TOKEN_NO_CACHE_HEADERS)


def _reload_failure_response(failure: ReloadUserFailure) -> Response:
    """Map the live-user revalidation failure onto its OAuth error, exhaustively, so a new
    ``ReloadUserFailure`` member is a type error here rather than silently 400ing."""
    match failure:
        case "unavailable":
            return _oauth_error(503, "temporarily_unavailable", _DB_UNAVAILABLE_DESCRIPTION)
        case "faulted":
            return _oauth_error(503, "temporarily_unavailable", _DB_FAULTED_DESCRIPTION)
        case "unresolvable":
            return _oauth_error(500, "server_error", "the gateway is not configured to resolve users")
        case "no_active_key":
            return _oauth_error(400, "invalid_grant", "the user for this grant is no longer active")
        case _:
            assert_never(failure)


def _subject_token_refusal_response(refusal: SubjectTokenRefusal) -> Response:
    match refusal.error:
        case "temporarily_unavailable":
            return _oauth_error(503, refusal.error, refusal.description)
        case "invalid_client":
            return _oauth_error(401, refusal.error, refusal.description)
        case "unsupported_grant_type" | "invalid_request" | "invalid_grant" | "invalid_scope" | "invalid_target":
            return _oauth_error(400, refusal.error, refusal.description)
        case _:
            assert_never(refusal.error)


def _mint_failure_response(failure: ProxyCredentialMintFailure) -> Response:
    match failure:
        case "not_a_member":
            return _oauth_error(
                400, "invalid_grant", "the user is no longer a member of the team this grant was issued for"
            )
        case "team_required":
            return _oauth_error(
                400, "invalid_grant", "this user belongs to a team; sign in again to get a credential issued for it"
            )
        case "unavailable" | "faulted" | "unresolvable" | "no_active_key":
            return _reload_failure_response(failure)
        case _:
            assert_never(failure)


def _resource_conflicts_with_scope(
    request: Request,
    resource: str | None,
    sealed_resource_server_ids: tuple[str, ...] | None,
    lookup_server: LookupGatewayServer = _lookup_gateway_server_by_identifier,
) -> bool:
    """True when a scoped grant is being redeemed for a DIFFERENT resource than the one
    sealed into it (RFC 8707 section 2.2: reject with ``invalid_target``). An absent
    ``resource`` never conflicts (the sealed scope still binds the minted session), the
    aggregate resource does not conflict with a single-server grant, and an unscoped grant
    ignores the parameter entirely."""
    if sealed_resource_server_ids is None or resource is None:
        return False
    if _is_aggregate_resource(request, resource):
        return False
    resolved: Final = resolve_scoped_resource_server(request, resource, lookup_server=lookup_server)
    return resolved is None or sealed_resource_server_ids != (resolved.server_id,)


async def aggregate_token(
    request: Request,
    grant_type: str,
    code: str | None,
    redirect_uri: str | None,
    client_id: str,
    code_verifier: str | None,
    refresh_token: str | None,
    master_key: str | None,
    reload_user: ReloadUser,
    cache: DualCache,
    resource: str | None = None,
    mint_proxy_credential: MintProxyCredential = _refuse_proxy_credential,
    subject_token: str | None = None,
    subject_token_type: str | None = None,
    requested_token_type: str | None = None,
    exchange_subject_token: ExchangeSubjectToken = _refuse_subject_token,
    assertion: str | None = None,
    client_secret: str | None = None,
    redeem_assertion: RedeemAssertion = _refuse_assertion,
    lookup_hosted_redirect_origin: Callable[[], Awaitable[str | None]] = _no_hosted_redirect_origin,
    lookup_vendor_credential: LookupVendorCredential = _unavailable_vendor_credential,
    lookup_server_by_id: LookupGatewayServer = _lookup_gateway_server_by_id,
    lookup_server_by_identifier: LookupGatewayServer = _lookup_gateway_server_by_identifier,
) -> Response:
    """The aggregate token verb: authorization_code and refresh_token grants for the
    identity-only session pair, or for the proxy-API credential when the grant was issued
    with that audience, and the RFC 8693 token exchange that turns an IdP token straight
    into the proxy-API credential. Every path re-validates the litellm user live before
    minting, so a deactivated user cannot obtain or renew a session."""
    signing: Final = resolve_session_signing(master_key, "mcp_gateway_dcr token grant")
    if isinstance(signing, Response):
        return signing
    issue: Final = _GrantIssuer(
        request=request,
        resource=resource,
        signing=signing,
        reload_user=reload_user,
        mint_proxy_credential=mint_proxy_credential,
        guard=_SingleUseGuard(cache),
    )
    if grant_type == "authorization_code":
        return await _authorization_code_grant(
            request=request,
            code=code,
            redirect_uri=redirect_uri,
            client_id=client_id,
            code_verifier=code_verifier,
            resource=resource,
            now=signing.now,
            issue=issue,
            lookup_hosted_redirect_origin=lookup_hosted_redirect_origin,
        )
    if grant_type == "refresh_token":
        return await _refresh_token_grant(
            request=request,
            refresh_token=refresh_token,
            client_id=client_id,
            resource=resource,
            signing=signing,
            issue=issue,
            lookup_hosted_redirect_origin=lookup_hosted_redirect_origin,
            lookup_vendor_credential=lookup_vendor_credential,
            lookup_server_by_id=lookup_server_by_id,
            lookup_server_by_identifier=lookup_server_by_identifier,
        )
    if grant_type == TOKEN_EXCHANGE_GRANT_TYPE:
        return await _token_exchange_grant(
            subject_token=subject_token,
            subject_token_type=subject_token_type,
            requested_token_type=requested_token_type,
            client_id=client_id,
            exchange_subject_token=exchange_subject_token,
            issue=issue,
        )
    if grant_type == JWT_BEARER_GRANT_TYPE:
        return await _jwt_bearer_grant(
            request=request,
            assertion=assertion,
            client_id=client_id,
            client_secret=client_secret,
            redeem_assertion=redeem_assertion,
            issue=issue,
        )
    return _oauth_error(
        400,
        "unsupported_grant_type",
        f"grant_type must be authorization_code, refresh_token, {TOKEN_EXCHANGE_GRANT_TYPE}, or {JWT_BEARER_GRANT_TYPE}",
    )


class _ProxyCredentialIssuer:
    """The proxy-API tail every grant for that audience shares once its own proof has checked
    out: refuse a rotation chain that was already ended, mint the live credential (which
    revalidates the user and the team membership against the database), then claim the
    single-use marker, ending the whole chain when the marker was already claimed. The claim
    comes AFTER minting so a transient DB 503 or a membership refusal never burns a
    still-valid grant, and it fails closed when it cannot be recorded."""

    def __init__(
        self, signing: SessionSigning, mint_proxy_credential: MintProxyCredential, guard: _SingleUseGuard
    ) -> None:
        self._signing: Final = signing
        self._mint_proxy_credential: Final = mint_proxy_credential
        self._guard: Final = guard

    async def __call__(
        self,
        principal: SessionPrincipal,
        claim_key: str,
        claim_ttl_seconds: int,
        replayed: str,
        family: str | None = None,
    ) -> Response:
        ended: Final = await _family_refusal(self._guard, family)
        if ended is not None:
            return ended
        minted: Final = await (
            self._mint_proxy_credential(
                principal.user_id,
                principal.team_id,
                allowed_routes=HOSTED_CLIENT_ROUTES,
                expires_in=HOSTED_CREDENTIAL_TTL_SECONDS,
                dpop_jkt=principal.dpop_jkt,
            )
            if principal.dpop_jkt is not None
            else self._mint_proxy_credential(principal.user_id, principal.team_id)
        )
        if not isinstance(minted, MintedProxyCredential):
            return _mint_failure_response(minted)
        refusal: Final = _claim_refusal(
            await self._guard.claim(claim_key, claim_ttl_seconds),
            replayed=lambda: _oauth_error(400, "invalid_grant", replayed),
        )
        if refusal is not None:
            return refusal
        return proxy_credential_response(minted, principal, self._signing, family=family)


class _GrantIssuer:
    """The tail every grant shares once its own proof (code + PKCE, or a refresh token)
    has checked out: revalidate the user live, claim the single-use marker, mint. The
    claim comes AFTER revalidation and minting so a transient DB 503 never burns a
    still-valid code or refresh token, and fails closed when it cannot be recorded."""

    def __init__(
        self,
        request: Request,
        resource: str | None,
        signing: SessionSigning,
        reload_user: ReloadUser,
        mint_proxy_credential: MintProxyCredential,
        guard: _SingleUseGuard,
    ) -> None:
        self._request: Final = request
        self._resource: Final = resource
        self._signing: Final = signing
        self._reload_user: Final = reload_user
        self._mint_proxy_credential: Final = mint_proxy_credential
        self._guard: Final = guard
        self._proxy_credential: Final = _ProxyCredentialIssuer(signing, mint_proxy_credential, guard)

    async def __call__(
        self,
        principal: SessionPrincipal,
        claim_key: str,
        claim_ttl_seconds: int,
        replayed: str,
        family: str | None = None,
        pre_claim_check: Callable[[], Awaitable[Response | None]] = _no_pre_claim_refusal,
    ) -> Response:
        match principal.audience:
            case None:
                return await self._issue_session_pair(
                    principal, claim_key, claim_ttl_seconds, replayed, family, pre_claim_check
                )
            case "proxy_api":
                return await self._issue_proxy_credential(principal, claim_key, claim_ttl_seconds, replayed, family)
            case _:
                assert_never(principal.audience)

    async def token_endpoint_proof(self, bound_key: str | None = None) -> DpopProof | Response:
        """This token request's proof, or the refusal for one that is missing, invalid, replayed or
        signed by another key than the grant is bound to."""
        proof: Final = await _unreplayed_proof(self._request, self._guard, "/token")
        if isinstance(proof, DpopProof) and (bound_key is None or hmac.compare_digest(proof.jkt, bound_key)):
            return proof
        if proof == "unavailable":
            return _oauth_error(503, "temporarily_unavailable", _CLAIM_UNAVAILABLE_DESCRIPTION)
        return _oauth_error(400, "invalid_dpop_proof", _DPOP_REQUIRED_DESCRIPTION)

    async def _issue_session_pair(
        self,
        principal: SessionPrincipal,
        claim_key: str,
        claim_ttl_seconds: int,
        replayed: str,
        family: str | None,
        pre_claim_check: Callable[[], Awaitable[Response | None]] = _no_pre_claim_refusal,
    ) -> Response:
        ended: Final = await _family_refusal(self._guard, family)
        if ended is not None:
            return ended
        failure: Final = await self._reload_user(principal.user_id)
        if failure is not None:
            return _reload_failure_response(failure)
        pre_claim_refusal: Final = await pre_claim_check()
        if pre_claim_refusal is not None:
            return pre_claim_refusal
        refusal: Final = _claim_refusal(
            await self._guard.claim(claim_key, claim_ttl_seconds),
            replayed=lambda: _oauth_error(400, "invalid_grant", replayed),
        )
        if refusal is not None:
            return refusal
        return _session_token_pair(principal, self._signing.keys, self._signing.now, family)

    async def _issue_proxy_credential(
        self, principal: SessionPrincipal, claim_key: str, claim_ttl_seconds: int, replayed: str, family: str | None
    ) -> Response:
        target_refusal: Final = self._proxy_api_target_refusal()
        if target_refusal is not None:
            return target_refusal
        return await self._proxy_credential(principal, claim_key, claim_ttl_seconds, replayed, family)

    async def exchange(
        self, subject_token: str, client_id: str, exchange_subject_token: ExchangeSubjectToken
    ) -> Response:
        """The RFC 8693 tail: prove the IdP token, then mint. No single-use marker, because
        the subject token stays a valid proof for as long as the IdP says it is and every
        exchange mints a fresh credential and refresh token of its own."""
        target_refusal: Final = self._proxy_api_target_refusal()
        if target_refusal is not None:
            return target_refusal
        identity: Final = await exchange_subject_token(subject_token, self._request)
        if isinstance(identity, SubjectTokenRefusal):
            return _subject_token_refusal_response(identity)
        principal: Final = SessionPrincipal(
            user_id=identity.user_id, client_id=client_id, audience=PROXY_API_AUDIENCE, team_id=identity.team_id
        )
        minted: Final = await self._mint_proxy_credential(principal.user_id, principal.team_id)
        if not isinstance(minted, MintedProxyCredential):
            return _mint_failure_response(minted)
        return proxy_credential_response(minted, principal, self._signing, issued_token_type=ACCESS_TOKEN_TOKEN_TYPE)

    async def redeem_assertion(
        self, assertion: str, client_id: str, client_secret: str | None, redeem_assertion: RedeemAssertion
    ) -> Response:
        """The RFC 7523 tail: prove the assertion and the requesting app, claim the assertion's
        ``jti`` before anything is minted (RFC 7523 section 3 makes a replayed ``jti`` a
        rejection, and the identity provider mints a fresh assertion cheaply, so a mint that
        fails after the claim costs the client one more round trip, never a replay window),
        then mint the proxy credential the user is revalidated for. No refresh token comes
        with it (RFC 7521 section 4.1): the app renews by asking its identity provider for a
        fresh assertion, which keeps the user's standing there in the loop."""
        target_refusal: Final = self._assertion_target_refusal()
        if target_refusal is not None:
            return target_refusal
        identity: Final = await redeem_assertion(assertion, client_id, client_secret, self._request)
        if isinstance(identity, SubjectTokenRefusal):
            return _subject_token_refusal_response(identity)
        refused: Final = _claim_refusal(
            await self._guard.claim(identity.replay_key, identity.replay_ttl_seconds),
            lambda: _oauth_error(400, "invalid_grant", "the assertion has already been redeemed"),
        )
        if refused is not None:
            return refused
        minted: Final = await self._mint_proxy_credential(
            identity.user_id, identity.team_id, allowed_routes=identity.allowed_routes, agent=identity.agent
        )
        if not isinstance(minted, MintedProxyCredential):
            return _mint_failure_response(minted)
        return assertion_credential_response(minted, identity.scope, identity.agent)

    def _assertion_target_refusal(self) -> Response | None:
        """An ID-JAG names the proxy origin or its MCP resource (``{base}/mcp``) as ``aud``, and an RFC
        8707 client sends that same value as ``resource``, so both are this grant's targets."""
        if self._resource is None or is_proxy_api_resource(self._request, self._resource):
            return None
        if self._resource.rstrip("/") == f"{get_request_base_url(self._request)}/mcp":
            return None
        return _oauth_error(
            400,
            "invalid_target",
            "resource does not match the proxy API or MCP resource this gateway issues credentials for",
        )

    def _proxy_api_target_refusal(self) -> Response | None:
        if self._resource is None or is_proxy_api_resource(self._request, self._resource):
            return None
        return _oauth_error(400, "invalid_target", "resource does not match the proxy API this grant was issued for")


async def _authorization_code_grant(
    request: Request,
    code: str | None,
    redirect_uri: str | None,
    client_id: str,
    code_verifier: str | None,
    resource: str | None,
    now: datetime,
    issue: _GrantIssuer,
    lookup_hosted_redirect_origin: Callable[[], Awaitable[str | None]],
) -> Response:
    if not code or not redirect_uri or not code_verifier:
        return _oauth_error(400, "invalid_request", "code, redirect_uri, and code_verifier are required")
    if not MIN_CODE_VERIFIER_LENGTH <= len(code_verifier) <= MAX_CODE_VERIFIER_LENGTH:
        return _oauth_error(400, "invalid_request", "code_verifier must be 43 to 128 characters (RFC 7636)")
    parsed: Final = _open_sealed(code, GATEWAY_AUTH_CODE_PREFIX, _GatewayAuthCode, _AUTH_CODE_DEBUG_KEY)
    if parsed is None:
        return _oauth_error(400, "invalid_grant", "the authorization code is invalid")
    if now.timestamp() >= parsed.exp:
        return _oauth_error(400, "invalid_grant", "the authorization code has expired")
    if client_id != parsed.client_id or redirect_uri != parsed.redirect_uri:
        return _oauth_error(400, "invalid_grant", "the authorization code was issued to a different client")
    if _resource_conflicts_with_scope(request, resource, parsed.resource_server_ids):
        return _oauth_error(400, "invalid_target", "resource does not match the scope this code was issued for")
    if not _pkce_verifier_matches(code_verifier, parsed.code_challenge):
        return _oauth_error(400, "invalid_grant", "PKCE verification failed")
    hosted: Final = parsed.audience is not None and not is_loopback_redirect_host(urlparse(parsed.redirect_uri))
    proof: Final = await issue.token_endpoint_proof() if hosted else None
    if isinstance(proof, Response):
        return proof
    if hosted and await _connected_app_for((parsed.redirect_uri,), lookup_hosted_redirect_origin) is None:
        return _oauth_error(400, "invalid_grant", _MOYAI_NOT_CONNECTED)
    # The marker's TTL derives from the code's own remaining lifetime so it outlives
    # whichever lifetime the code was minted with.
    return await issue(
        SessionPrincipal(
            user_id=parsed.user_id,
            client_id=client_id,
            resource_server_ids=parsed.resource_server_ids,
            audience=parsed.audience,
            team_id=parsed.team_id,
            dpop_jkt=None if proof is None else proof.jkt,
        ),
        claim_key=f"{_USED_CODE_CACHE_PREFIX}{parsed.jti}",
        claim_ttl_seconds=parsed.exp - int(now.timestamp()) + _CLAIM_TTL_BUFFER_SECONDS,
        replayed="the authorization code was already used",
    )


async def _unreplayed_proof(
    request: Request, guard: _SingleUseGuard, route: str, access_token: str | None = None
) -> DpopProof | Literal["invalid", "unavailable"]:
    """The request's DPoP proof when it is valid for this exact method, URL and credential and its
    ``jti`` has not been presented before, on the token endpoint and the API alike. A claim the shared
    store could not record is ``unavailable``, never ``invalid``, so the client keeps its grant and retries."""
    proof: Final = open_dpop_proof(
        request.headers.get("dpop"),
        method=request.method,
        url=f"{get_request_base_url(request)}{route}",
        now=datetime.now(timezone.utc).timestamp(),
        access_token=access_token,
    )
    if proof is None:
        return "invalid"
    claimed: Final = await guard.claim(
        f"{_DPOP_REPLAY_CACHE_PREFIX}{proof.jkt}:{proof.jti}", 2 * DPOP_PROOF_WINDOW_SECONDS
    )
    return proof if claimed == "first" else "invalid" if claimed == "replayed" else "unavailable"


async def require_dpop_proof(
    request: Request, route: str, access_token: str, dpop_jkt: object, cache: DualCache
) -> None:
    """Refuse a request carrying a key-bound proxy credential unless it also carries a fresh, unreplayed
    proof signed by the key the credential is bound to."""
    proof: Final = await _unreplayed_proof(request, _SingleUseGuard(cache), route, access_token)
    if isinstance(proof, DpopProof) and isinstance(dpop_jkt, str) and hmac.compare_digest(proof.jkt, dpop_jkt):
        return
    if proof == "unavailable":
        raise HTTPException(status_code=503, detail=_CLAIM_UNAVAILABLE_DESCRIPTION)
    raise HTTPException(
        status_code=401,
        detail="This credential is bound to a client key: send a fresh DPoP proof for this request",
        headers={"WWW-Authenticate": f'DPoP error="invalid_dpop_proof", algs="{DPOP_ALGORITHM}"'},
    )


def _open_presented_refresh_token(
    refresh_token: str | None, client_id: str, signing: SessionSigning
) -> SessionRefreshOpened | Response:
    if not refresh_token:
        return _oauth_error(400, "invalid_request", "refresh_token is required")
    opened: Final = open_session_refresh_bearer(refresh_token, signing.keys, signing.now, expected_client_id=client_id)
    if not isinstance(opened, SessionRefreshOpened):
        return _oauth_error(400, "invalid_grant", "the refresh token is invalid for this client")
    return opened


def _refresh_target_server(
    request: Request,
    principal: SessionPrincipal,
    resource: str | None,
    lookup_server_by_id: LookupGatewayServer,
    lookup_server_by_identifier: LookupGatewayServer,
) -> MCPServer | None:
    if principal.audience is not None:
        return None
    server_ids: Final = principal.resource_server_ids
    if server_ids is None:
        return resolve_scoped_resource_server(request, resource, lookup_server=lookup_server_by_identifier)
    if len(server_ids) == 1:
        return lookup_server_by_id(server_ids[0])
    return None


async def _vendor_credential_refusal(
    request: Request,
    principal: SessionPrincipal,
    resource: str | None,
    lookup_server_by_id: LookupGatewayServer,
    lookup_server_by_identifier: LookupGatewayServer,
    lookup_vendor_credential: LookupVendorCredential,
) -> Response | None:
    server: Final = _refresh_target_server(
        request, principal, resource, lookup_server_by_id, lookup_server_by_identifier
    )
    if server is None or not _requires_vendor_credential(server):
        return None
    credential: Final = await lookup_vendor_credential(principal.user_id, server)
    match credential:
        case "present":
            return None
        case "absent":
            return _oauth_error(400, "invalid_grant", _MISSING_VENDOR_CREDENTIAL_DESCRIPTION)
        case "unavailable":
            return _oauth_error(503, "temporarily_unavailable", _DB_UNAVAILABLE_DESCRIPTION)
        case _:
            assert_never(credential)


async def _refresh_token_grant(
    request: Request,
    refresh_token: str | None,
    client_id: str,
    resource: str | None,
    signing: SessionSigning,
    issue: _GrantIssuer,
    lookup_hosted_redirect_origin: Callable[[], Awaitable[str | None]],
    lookup_vendor_credential: LookupVendorCredential,
    lookup_server_by_id: LookupGatewayServer,
    lookup_server_by_identifier: LookupGatewayServer,
) -> Response:
    opened: Final = _open_presented_refresh_token(refresh_token, client_id, signing)
    if isinstance(opened, Response):
        return opened
    if _resource_conflicts_with_scope(
        request, resource, opened.principal.resource_server_ids, lookup_server=lookup_server_by_identifier
    ):
        return _oauth_error(400, "invalid_target", "resource does not match the scope this token was issued for")
    bound_key: Final = opened.principal.dpop_jkt
    unproven: Final = await issue.token_endpoint_proof(bound_key) if bound_key is not None else None
    if isinstance(unproven, Response):
        return unproven
    if bound_key is not None:
        client: Final = open_gateway_dcr_client(client_id)
        if client is None or await _connected_app_for(client.redirect_uris, lookup_hosted_redirect_origin) is None:
            return _oauth_error(400, "invalid_grant", _MOYAI_NOT_CONNECTED)

    async def check_vendor_credential() -> Response | None:
        return await _vendor_credential_refusal(
            request=request,
            principal=opened.principal,
            resource=resource,
            lookup_server_by_id=lookup_server_by_id,
            lookup_server_by_identifier=lookup_server_by_identifier,
            lookup_vendor_credential=lookup_vendor_credential,
        )

    # Refresh-token rotation (OAuth 2.0 Security BCP section 4.13): the presented refresh token is
    # single-use, so a captured or replayed refresh token cannot mint a second pair after the
    # legitimate holder rotated. A replay refuses only itself, never the chain (section 4.13.2's
    # chain ending): Claude Code renews from its in-memory copy, so a second terminal on the same
    # machine presents the token the first one already rotated, then recovers from the shared
    # credential file, and the chain it recovers into has to be alive. Only a revocation ends it.
    return await issue(
        opened.principal,
        claim_key=_refresh_claim_key(opened.jti),
        claim_ttl_seconds=_REFRESH_CLAIM_TTL_SECONDS,
        replayed=_REFRESH_REPLAYED_DESCRIPTION,
        family=opened.family,
        pre_claim_check=check_vendor_credential,
    )


async def refresh_proxy_credential(
    refresh_token: str | None,
    client_id: str,
    master_key: str | None,
    cache: DualCache,
    mint_proxy_credential: MintProxyCredential,
) -> Response:
    """The refresh_token grant for a fixed public client the gateway never registered (the
    Claude Code CLI, which presents no client_id of its own): the token must have been minted
    for ``client_id`` with the proxy-API audience, the credential is re-minted live, and the
    presented token rotates under the same single-use record the DCR flow burns, so one
    revocation covers both front doors. The identity-only session pair is never issued here:
    a token of that audience answers invalid_grant even when its client binding matches."""
    signing: Final = resolve_session_signing(master_key, "mcp_gateway refresh grant")
    if isinstance(signing, Response):
        return signing
    opened: Final = _open_presented_refresh_token(refresh_token, client_id, signing)
    if isinstance(opened, Response):
        return opened
    if opened.principal.audience != PROXY_API_AUDIENCE:
        return _oauth_error(400, "invalid_grant", "the refresh token is invalid for this client")
    issue: Final = _ProxyCredentialIssuer(signing, mint_proxy_credential, _SingleUseGuard(cache))
    return await issue(
        opened.principal,
        claim_key=_refresh_claim_key(opened.jti),
        claim_ttl_seconds=_REFRESH_CLAIM_TTL_SECONDS,
        replayed=_REFRESH_REPLAYED_DESCRIPTION,
        family=opened.family,
    )


async def _jwt_bearer_grant(
    request: Request,
    assertion: str | None,
    client_id: str,
    client_secret: str | None,
    redeem_assertion: RedeemAssertion,
    issue: _GrantIssuer,
) -> Response:
    if not assertion:
        return _oauth_error(400, "invalid_request", "assertion is required")
    return await issue.redeem_assertion(assertion, client_id, client_secret, redeem_assertion)


async def _token_exchange_grant(
    subject_token: str | None,
    subject_token_type: str | None,
    requested_token_type: str | None,
    client_id: str,
    exchange_subject_token: ExchangeSubjectToken,
    issue: _GrantIssuer,
) -> Response:
    """RFC 8693 token exchange for a registered native client that already holds an IdP
    token: the gateway proves the token the way its JWT auth does and answers with the
    proxy-API credential, so a fresh laptop with only an IdP login gets a gateway key
    without a browser round trip. The client must be registered because the refresh token
    in the answer is bound to it."""
    if not is_gateway_dcr_client_id(client_id) or open_gateway_dcr_client(client_id) is None:
        return _oauth_error(401, "invalid_client", "unknown or malformed client_id")
    if not subject_token or not subject_token_type:
        return _oauth_error(400, "invalid_request", "subject_token and subject_token_type are required")
    if subject_token_type not in SUBJECT_TOKEN_TYPES:
        return _oauth_error(
            400, "invalid_request", f"subject_token_type must be one of {', '.join(sorted(SUBJECT_TOKEN_TYPES))}"
        )
    if requested_token_type is not None and requested_token_type != ACCESS_TOKEN_TOKEN_TYPE:
        return _oauth_error(400, "invalid_request", f"requested_token_type must be {ACCESS_TOKEN_TOKEN_TYPE}")
    return await issue.exchange(subject_token, client_id, exchange_subject_token)


async def revoke_refresh_token(token: str, client_id: str, master_key: str | None, cache: DualCache) -> Response:
    """RFC 7009 revocation for the gateway's refresh tokens: burn the presented token's
    ``jti`` and the rotation chain it belongs to, so no rotation of it, whoever holds one,
    mints again (section 2.1: the grant is revoked, not one token). Access tokens are
    stateless and expire on their own (the proxy-API credential within
    ``CLI_JWT_EXPIRATION_HOURS``), so per RFC 7009 section 2.2 an unrecognized or already
    dead token still answers 200; only an unknown client is refused. A live token whose
    burn could not be recorded in the shared backend answers 503 (section 2.2.1), so the
    client knows the token still stands and retries instead of reporting a logout that
    never happened."""
    if not is_gateway_dcr_client_id(client_id) or open_gateway_dcr_client(client_id) is None:
        return _oauth_error(401, "invalid_client", "unknown or malformed client_id")
    return await revoke_session_refresh_token(token, client_id, master_key, cache)


async def revoke_session_refresh_token(
    token: str, client_id: str, master_key: str | None, cache: DualCache
) -> Response:
    """The client-agnostic half of RFC 7009 revocation, shared with the fixed public clients
    the gateway never registered: burn the presented refresh token's ``jti`` and its rotation
    chain when it was issued to ``client_id``, answer 200 for anything else (an access token,
    a dead or foreign token, garbage), and 503 when a burn could not be recorded in the shared
    backend. The chain marker is written first: a fault between the two writes then leaves
    every token of the chain refused rather than a descendant still renewable, and the retry
    the 503 asks for only has the presented ``jti`` left to burn."""
    signing: Final = resolve_session_signing(master_key, "mcp_gateway revoke")
    if isinstance(signing, Response):
        return signing
    opened: Final = open_session_refresh_bearer(token, signing.keys, signing.now, expected_client_id=client_id)
    if isinstance(opened, SessionRefreshOpened):
        guard: Final = _SingleUseGuard(cache)
        ended: Final = await guard.claim(_refresh_family_key(opened.family), _REFRESH_CLAIM_TTL_SECONDS)
        burned: Final = await guard.claim(_refresh_claim_key(opened.jti), _REFRESH_CLAIM_TTL_SECONDS)
        if "unavailable" in (burned, ended):
            return _oauth_error(503, "temporarily_unavailable", _CLAIM_UNAVAILABLE_DESCRIPTION)
    return Response(content="{}", media_type="application/json", headers=TOKEN_NO_CACHE_HEADERS)


def _inactive_introspection_response() -> Response:
    """RFC 7662 section 2.2: any token the gateway cannot vouch for, whatever the reason
    (wrong family, bad signature, expired, revoked, or a deactivated user), answers 200
    with ``active: false`` and nothing else, so introspection is not a token oracle."""
    return JSONResponse(status_code=200, content={"active": False}, headers=TOKEN_NO_CACHE_HEADERS)


def _active_introspection_response(opened: OpenedSessionToken) -> Response:
    principal: Final = opened.principal
    optional_claims: Final = {
        key: value
        for key, value in (
            ("token_type", "Bearer" if opened.kind == "session" else None),
            ("team_id", principal.team_id),
            (
                "resource_server_id",
                principal.resource_server_ids[0]
                if principal.resource_server_ids is not None and len(principal.resource_server_ids) == 1
                else None,
            ),
            (
                "resource_server_ids",
                list(principal.resource_server_ids)
                if principal.resource_server_ids is not None and len(principal.resource_server_ids) > 1
                else None,
            ),
            ("audience", principal.audience),
        )
        if value is not None
    }
    return JSONResponse(
        status_code=200,
        content={
            "active": True,
            "iss": SESSION_ISSUER,
            "sub": principal.user_id,
            "client_id": principal.client_id,
            "jti": opened.jti,
            "iat": opened.iat,
            "exp": opened.exp,
            "kind": opened.kind,
            **optional_claims,
        },
        headers=TOKEN_NO_CACHE_HEADERS,
    )


async def introspect_gateway_token(
    token: str,
    master_key: str | None,
    reload_user: ReloadUser,
    cache: DualCache,
) -> Response:
    """RFC 7662 introspection for the gateway's session tokens, so an external gateway
    (Kong, an API management layer) can validate a LiteLLM-issued MCP session credential
    without holding the signing secret. The caller is already authenticated by the route
    (section 2.1). Active means everything admission itself would require: valid signature
    under the configured session signing keys, unexpired, not a revoked or rotated refresh
    token, and a litellm user that is still live, so a deactivated user's outstanding
    tokens introspect as inactive immediately. A shared-backend or DB outage answers 503
    rather than guessing in either direction."""
    if master_key is None:
        verbose_logger.error("mcp_gateway_dcr introspect rejected: no master_key configured")
        return _oauth_error(500, "server_error", "the gateway has no master key configured")
    keys: Final = active_session_signing_keys(master_key)
    if isinstance(keys, SessionSigningConfigError):
        verbose_logger.error("mcp_gateway_dcr introspect rejected: %s", keys.detail)
        return _oauth_error(500, "server_error", keys.detail)
    now: Final = datetime.now(timezone.utc)
    if is_session_token(token):
        opened = open_session_token(token, keys, now)
    elif is_session_refresh_token(token):
        opened = open_session_refresh_token(token, keys, now)
    else:
        return _inactive_introspection_response()
    if not isinstance(opened, OpenedSessionToken):
        return _inactive_introspection_response()
    if opened.kind == "session_refresh":
        guard: Final = _SingleUseGuard(cache)
        used: Final = await guard.peek(_refresh_claim_key(opened.jti))
        ended: Final = await guard.peek(_refresh_family_key(opened.family))
        if "unavailable" in (used, ended):
            return _oauth_error(503, "temporarily_unavailable", _CLAIM_UNAVAILABLE_DESCRIPTION)
        if "claimed" in (used, ended):
            return _inactive_introspection_response()
    failure: Final = await reload_user(opened.principal.user_id)
    if failure == "unavailable" or failure == "faulted":
        return _reload_failure_response(failure)
    if failure is not None:
        return _inactive_introspection_response()
    return _active_introspection_response(opened)
