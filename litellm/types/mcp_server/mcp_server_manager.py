import json
import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Annotated, Any, Final, Literal, Protocol, TypeAlias
from urllib.parse import urlsplit

from pydantic import (
    AfterValidator,
    ConfigDict,
    Field,
    HttpUrl,
    TypeAdapter,
    ValidationInfo,
    field_validator,
    model_validator,
)
from typing_extensions import Self

from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.mcp import (
    DEFAULT_SUBJECT_TOKEN_TYPE,
    MCPAuth,
    MCPAuthType,
    MCPTokenEndpointAuthMethod,
    MCPTransportType,
    MCPUpstreamProtocol,
    normalize_upstream_header_name,
    validate_mcp_protocol_transport,
)
from litellm.types.mcp_server.auth_profile import MCPAuthProfiles

MAX_TOOLS_LIST_CACHE_TTL_SECONDS: Final = 365 * 24 * 60 * 60
_TOOLS_LIST_CACHE_TTL_SECONDS: Final = TypeAdapter[int](
    Annotated[int, Field(ge=0, le=MAX_TOOLS_LIST_CACHE_TTL_SECONDS)]
)


MCPResourceURIMatch: TypeAlias = Literal["strict", "path_only"]


# MCPInfo now allows arbitrary additional fields for custom metadata
def _validate_mcp_protocol_metadata(value: dict[str, object]) -> dict[str, object]:
    if "protocol_version" in value:
        TypeAdapter[MCPUpstreamProtocol](MCPUpstreamProtocol).validate_python(value["protocol_version"])
    if "skip_tool_output_validation" in value:
        TypeAdapter[bool](bool).validate_python(value["skip_tool_output_validation"], strict=True)
    if "resource_uri_match" in value:
        TypeAdapter[MCPResourceURIMatch](MCPResourceURIMatch).validate_python(value["resource_uri_match"])
    if "tools_list_cache_ttl_seconds" in value:
        _TOOLS_LIST_CACHE_TTL_SECONDS.validate_python(value["tools_list_cache_ttl_seconds"], strict=True)
    return value


MCPInfo = Annotated[dict[str, Any], AfterValidator(_validate_mcp_protocol_metadata)]


def _validate_event_callback_base(value: str) -> str:
    url: Final = HttpUrl(value)
    if (
        url.scheme != "https"
        or not urlsplit(value).netloc
        or any(part is not None for part in (url.username, url.password, url.query, url.fragment))
    ):
        raise ValueError(
            "MCP Events callback base must be an absolute HTTPS URL without credentials, query or fragment"
        )
    return str(url).rstrip("/")


MCPEventCallbackBase: TypeAlias = Annotated[str, AfterValidator(_validate_event_callback_base)]


def _blank_claim_name_to_none(value: str | None) -> str | None:
    return (value or "").strip() or None


JwtClaimPath: TypeAlias = Annotated[str | None, AfterValidator(_blank_claim_name_to_none)]

_OAUTH_SCOPE_TOKEN: Final = re.compile(r"[\x21\x23-\x5B\x5D-\x7E]+")


def validate_oauth_scope_token(value: str) -> str:
    if not _OAUTH_SCOPE_TOKEN.fullmatch(value):
        raise ValueError(
            "OAuth scope names must be non-empty RFC 6749 scope-token values "
            "(printable ASCII without spaces, quotes, or backslashes)."
        )
    return value


OAuthScopeToken: TypeAlias = Annotated[str, AfterValidator(validate_oauth_scope_token)]


class MCPOAuthMetadata(LiteLLMBaseModel):
    authorization_server_metadata: Mapping[str, object] | None = Field(default=None, exclude=True)
    scopes: list[str] | None = None
    """Resource-driven scopes for the authorization request: the RFC 9728 protected-resource
    ``scopes_supported``, or the ``scope`` from the WWW-Authenticate 401 challenge when the resource
    supplied one, else the authorization server's ``scopes_supported``. This is the scope value a
    client requests per the MCP authorization spec Scope Selection Strategy; scope minimization and
    inflation control are the authorization server's and user's job at consent (RFC 6749 §3.3), not
    the client's."""
    authorization_url: str | None = None
    token_url: str | None = None
    registration_url: str | None = None
    client_id_metadata_document_supported: bool | None = None
    authorization_response_iss_parameter_supported: bool = False
    discovered_issuer: str | None = None
    """The ``issuer`` the authorization-server metadata document self-attests (RFC 8414). Persisted
    trust-on-first-use as the server's ``issuer`` when none is configured, so that later rebuilds
    anchor discovery on it (RFC 8414 §3.3) and a subsequently compromised resource cannot re-point
    it. Never overwrites an admin-configured issuer."""
    from_origin_fallback: bool = False
    """True when the metadata came from guessing the resource origin as its authorization
    server rather than from an RFC 9728/8414-advertised document. Guessed endpoints are
    usable in memory but must never be persisted as configuration."""


def resolve_configured_oauth2_flow(
    *,
    auth_type: MCPAuthType | None,
    oauth2_flow: str | None,
    token_url: str | None,
    authorization_url: str | None,
    client_id: str | None,
    client_secret: str | None,
) -> Literal["client_credentials", "authorization_code"] | None:
    """Resolve a configured or legacy OAuth grant for write validation and request handling."""
    if oauth2_flow in ("client_credentials", "authorization_code"):
        return oauth2_flow
    if oauth2_flow or auth_type != MCPAuth.oauth2 or authorization_url:
        return None
    if token_url and client_id and client_secret:
        return "client_credentials"
    return None


def resolve_test_oauth2_flow(
    *,
    oauth2_flow: Literal["client_credentials", "authorization_code"] | None,
    token_url: str | None,
    client_id: str | None,
    client_secret: str | None,
) -> Literal["client_credentials", "authorization_code"] | None:
    """The grant a test of an unsaved server signs in with."""
    flow: Final = oauth2_flow or ("client_credentials" if client_id and client_secret and token_url else None)
    # client_credentials requires token_url to fetch a token; without it the
    # incoming auth header would be dropped with nothing to replace it.
    return None if flow == "client_credentials" and not token_url else flow


class MCPOAuthIdentityBinding(LiteLLMBaseModel):
    """Per-server policy binding stored per-user OAuth credentials to the authenticated LiteLLM caller.

    When enabled for an interactive oauth2 server, the token relay validates the upstream OIDC
    ``id_token`` (signature via the pinned issuer's JWKS, issuer, audience, expiry, nonce) and compares its
    principal claim to the LiteLLM caller's trusted identity before the token is returned, stored,
    or cached. ``audit`` logs mismatches without changing behavior; ``enforce`` fails closed with
    403 ``oauth_principal_mismatch`` and disables the direct ``oauth-user-credential`` POST, which
    would otherwise bypass validation with an arbitrary opaque token.
    """

    mode: Literal["disabled", "audit", "enforce"] = "disabled"
    issuer: str
    jwks_url: str | None = None
    audiences: list[str] = Field(min_length=1)  # mutable-ok: public Pydantic schema requires list values
    principal_claim: str = "email"
    caller_field: Literal["user_email", "user_id"] = "user_email"
    require_email_verified: bool = True

    def flow_error(self, *, per_user: bool, delegated: bool) -> str | None:
        if self.mode != "disabled" and (not per_user or delegated):
            return "oauth_identity_binding requires gateway-managed per-user OAuth2 credentials"
        return None


def _is_http_url(value: str) -> bool:
    parsed: Final = urlsplit(value)
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


class MCPAcceptedIssuer(LiteLLMBaseModel):
    """One issuer whose forwarded tokens a server takes. Without ``jwks_url`` the keys come from the matching
    ``litellm_jwtauth`` issuer, else OIDC discovery."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    issuer: str
    jwks_url: str | None = None

    @field_validator("issuer")
    @classmethod
    def _issuer_is_named(cls, issuer: str) -> str:
        if not issuer.strip():
            raise ValueError("issuer must not be blank")
        return issuer

    @field_validator("jwks_url")
    @classmethod
    def _jwks_url_is_http(cls, jwks_url: str | None) -> str | None:
        if jwks_url is not None and not _is_http_url(jwks_url):
            raise ValueError("jwks_url must be an http(s) URL")
        return jwks_url

    @model_validator(mode="after")
    def _keys_can_be_found(self) -> Self:
        if self.jwks_url is None and not _is_http_url(self.issuer):
            raise ValueError("an issuer without jwks_url must be an http(s) URL")
        return self


def _no_issuer_twice(accepted: tuple[MCPAcceptedIssuer, ...]) -> tuple[MCPAcceptedIssuer, ...]:
    if len({entry.issuer for entry in accepted}) != len(accepted):
        raise ValueError("accepted_issuers lists an issuer twice")
    return accepted


MCPAcceptedIssuers: TypeAlias = Annotated[tuple[MCPAcceptedIssuer, ...], AfterValidator(_no_issuer_twice)]


class TokenChecked(Protocol):
    """What the token check rules read from a server, loaded or saved."""

    @property
    def auth_type(self) -> str | None: ...
    @property
    def accepted_audiences(self) -> Sequence[str]: ...
    @property
    def accepted_issuers(self) -> Sequence[MCPAcceptedIssuer]: ...
    @property
    def accepted_scopes(self) -> Sequence[str]: ...
    @property
    def required_scopes(self) -> Sequence[str]: ...
    @property
    def extra_headers(self) -> Sequence[str] | None: ...
    @property
    def oauth_passthrough(self) -> bool: ...
    @property
    def delegate_auth_to_upstream(self) -> bool: ...


_FORWARDING_AUTH_TYPES: Final = (MCPAuth.true_passthrough, MCPAuth.oauth_delegate)


def unused_issuers_error(server: TokenChecked) -> str | None:
    """Why ``accepted_issuers`` may not be set on this server: it would never be read. Or None."""
    if not server.accepted_issuers or server.auth_type in _FORWARDING_AUTH_TYPES:
        return None
    return "accepted_issuers needs auth_type true_passthrough or oauth_delegate"


def token_check_error(server: TokenChecked) -> str | None:
    """Why a server with these fields may not be saved or run, or None."""
    if not server.accepted_audiences:
        if server.accepted_scopes or server.required_scopes:
            return "scope checks require at least one accepted_audiences entry"
        return "accepted_issuers requires at least one accepted_audiences entry" if server.accepted_issuers else None
    if server.auth_type in _FORWARDING_AUTH_TYPES:
        return None
    still_forwarded: Final = (
        any(header.lower() == "authorization" for header in server.extra_headers or ())
        or server.oauth_passthrough
        or (server.auth_type == MCPAuth.oauth2 and server.delegate_auth_to_upstream)
    )
    if not still_forwarded:
        return None
    return "token checks need auth_type true_passthrough or oauth_delegate to forward the caller's Authorization"


class MCPServerEventsConfig(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = False
    allowed_events: tuple[str, ...] | None = Field(
        default=None,
        min_length=1,
        description="Event names or globs this server may publish. Omit for every event; set enabled false for none.",
    )
    min_poll_interval_ms: int = Field(default=1000, ge=0)
    legacy_webhook_id_equals_event_id: bool = False


class PinnedMCPTool(LiteLLMBaseModel):
    """One tool of an admin-pinned catalog: the definition tools/list keeps serving.

    A pin stored before title, annotations, output_schema, and icons were pinned leaves them out of ``model_fields_set``,
    and those fields are then neither compared nor served until an admin re-pins the server.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    description: str = ""
    input_schema: dict[str, object] = Field(default_factory=dict)
    title: str | None = None
    annotations: dict[str, object] | None = None
    output_schema: dict[str, object] | None = None
    icons: list[dict[str, object]] | None = None


_PINNED_TOOLS: Final[TypeAdapter[dict[str, PinnedMCPTool] | None]] = TypeAdapter(dict[str, PinnedMCPTool] | None)


def parse_pinned_tools(value: object) -> dict[str, PinnedMCPTool] | None:
    decoded: Final = json.loads(value) if isinstance(value, str) and value else value
    return _PINNED_TOOLS.validate_python(decoded or None)


def _is_empty(value: object) -> bool:
    return not value


def _is_unset(value: object) -> bool:
    return value is None


class MCPServer(LiteLLMBaseModel):
    auth_profile_id: str | None = Field(default=None, exclude=True)
    server_id: str
    name: str
    alias: str | None = None
    server_name: str | None = None
    url: str | None = None
    transport: MCPTransportType
    protocol_version: MCPUpstreamProtocol = "auto"
    spec_path: str | None = None
    auth_type: MCPAuthType | None = None
    authentication_token: str | None = None
    instructions: str | None = None
    mcp_info: MCPInfo | None = None
    description: str | None = None
    extra_headers: list[str] | None = (
        None  # allow admin to specify which headers to forward from client to the MCP server
    )
    allowed_tools: list[str] | None = None
    disallowed_tools: list[str] | None = None
    tool_name_to_display_name: dict[str, str] | None = None
    tool_name_to_description: dict[str, str] | None = None
    pinned_tools: dict[str, PinnedMCPTool] | None = None
    guardrails: tuple[str, ...] | None = None
    allowed_params: dict[str, list[str]] | None = None  # map of tool names to allowed parameter lists
    static_headers: dict[str, str] | None = None  # static headers to forward to the MCP server
    # Admin-configured env vars. Each entry is {name, value, scope, description}.
    # scope=="global" values are interpolated into static_headers using ${NAME}.
    # scope=="user" values must be supplied per-user.
    env_vars: list[dict[str, object]] | None = None
    # OAuth-specific fields
    authorization_server_metadata: Mapping[str, object] | None = Field(default=None, exclude=True)
    client_id: str | None = None
    client_secret: str | None = None
    issuer: str | None = None
    issuer_is_anchored: bool = False
    client_id_metadata_document_supported: bool | None = None
    authorization_response_iss_parameter_supported: bool = False
    dcr_issuer: str | None = None
    dcr_server_url: str | None = None
    scopes: list[str] | None = None
    authorization_url: str | None = None
    token_url: str | None = None
    registration_url: str | None = None
    # Endpoints exactly as an admin stored them, unlike the resolved fields above which an anchored
    # issuer empties (RFC 8414 section 3.3). Management reads serve these so the edit form does not
    # load blanks and then save those blanks over the stored config.
    configured_authorization_url: str | None = None
    configured_token_url: str | None = None
    configured_registration_url: str | None = None
    oauth_endpoints_from_config: bool = Field(default=False, frozen=True, exclude=True)
    admin_trusted_oauth_urls: Mapping[str, str] = Field(default_factory=dict, frozen=True, exclude=True)
    configured_scopes: tuple[str, ...] | None = None
    # How the gateway authenticates to the upstream token endpoint. When
    # "client_secret_basic" the credentials go in an HTTP Basic Authorization
    # header (omitted from the body); None defaults to "client_secret_post".
    token_endpoint_auth_method: MCPTokenEndpointAuthMethod | None = None
    # RFC 8707 resource for upstream OAuth and RFC 8693. "auto" derives it from the server URL.
    upstream_resource: str | None = None
    # Which upstream header carries the credential LiteLLM resolves for this server (the minted
    # OAuth token, or the static key). None keeps RFC 6750's default, ``Authorization``. An ESB or
    # API gateway that terminates its own credential in a private header needs this so a second,
    # operator-configured ``Authorization`` can pass through to the origin untouched.
    upstream_token_header: str | None = None

    @field_validator("upstream_token_header")
    @classmethod
    def _check_upstream_token_header(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        normalized: Final = normalize_upstream_header_name(value)
        if normalized is None:
            raise ValueError(f"upstream_token_header must be a valid HTTP header name (RFC 7230 token), got {value!r}")
        return normalized

    # AWS SigV4 fields
    aws_access_key_id: str | None = None
    aws_secret_access_key: str | None = None
    aws_session_token: str | None = None
    aws_region_name: str | None = None
    aws_service_name: str | None = None  # defaults to "bedrock-agentcore"
    aws_role_name: str | None = None  # IAM role ARN for STS AssumeRole
    aws_session_name: str | None = None  # session name for CloudTrail auditing
    # Token Exchange (OBO) fields
    token_exchange_endpoint: str | None = None
    audience: str | None = None
    subject_token_type: str = DEFAULT_SUBJECT_TOKEN_TYPE
    # ID-JAG fields (draft-ietf-oauth-identity-assertion-authz-grant).
    # Leg 1 reuses token_exchange_endpoint (IdP org-AS), audience (resource-AS
    # identifier), scopes, subject_token_type, client_id/client_secret. Leg 2
    # posts the ID-JAG assertion to id_jag_resource_token_endpoint.
    id_jag_resource_token_endpoint: str | None = None
    id_jag_resource: str | None = None
    id_jag_subject_source: str | None = None
    id_jag_resource_client_id: str | None = Field(
        default=None,
        description="OAuth client identifier used at the ID-JAG resource authorization server.",
    )
    id_jag_resource_client_secret: str | None = Field(
        default=None,
        description="OAuth client secret used at the ID-JAG resource authorization server.",
    )
    client_private_key: str | None = None
    client_private_key_id: str | None = None
    client_assertion_signing_alg: str = "RS256"
    # Wire dialect: "rfc8693" (standard token-exchange grant) or "entra_obo" (Microsoft Entra
    # On-Behalf-Of, the RFC 7523 jwt-bearer grant + requested_token_use extension)
    token_exchange_profile: str = "rfc8693"
    # Stdio-specific fields
    command: str | None = None
    args: list[str] | None = None
    env: dict[str, str] | None = None
    access_groups: list[str] | None = None
    allow_all_keys: bool = False
    available_on_public_internet: bool = True
    # Deprecated opt-in to upstream-delegated authentication for ``oauth2``
    # servers. A bare ``Authorization`` that is not a LiteLLM credential is the
    # upstream token and is forwarded; see
    # ``MCPRequestHandler._admit_legacy_delegate_bearer``. New servers should use
    # ``true_passthrough`` or ``oauth_delegate``.
    #
    # Honored only for ``auth_type == oauth2``; ignored for any other
    # ``auth_type``. OAuth pass-through for non-oauth2 servers
    # (``auth_type in (None, MCPAuth.none)``) is a separate, explicit opt-in —
    # see ``oauth_passthrough`` / ``is_oauth_passthrough``.
    delegate_auth_to_upstream: bool = False
    # Explicit opt-in to OAuth pass-through for non-oauth2 servers. When this
    # is ``True`` AND ``auth_type in (None, MCPAuth.none)`` AND ``extra_headers``
    # contains ``Authorization``, the gateway proxies upstream
    # ``/.well-known/oauth-protected-resource`` metadata, emits spec-compliant
    # 401 challenges when no bearer is supplied, and propagates upstream
    # 401/403 responses instead of swallowing them. See ``is_oauth_passthrough``.
    #
    # Intentionally distinct from ``delegate_auth_to_upstream`` (oauth2-only):
    # reusing that flag would silently change behavior for servers that forward
    # ``Authorization`` for non-OAuth reasons (e.g. static bearer tokens). Must
    # be set explicitly to avoid regressing servers that did not opt in.
    oauth_passthrough: bool = False
    # Opt-in: copy the client's custom ``params._meta`` keys onto the upstream
    # ``tools/call`` (#51171). Keys the protocol or the gateway own are never
    # forwarded; see ``client_meta_for_upstream``.
    forward_client_meta: bool = False
    dcr_bridge: bool | None = None
    upstream_resource_metadata_url: str | None = Field(default=None, exclude=True)
    registration_checked: bool = Field(default=False, exclude=True)
    use_litellm_resource_url: bool = Field(default=False, exclude=True)
    resource_metadata_cache_ttl_seconds: int | None = Field(default=None, exclude=True)
    accepted_audiences: tuple[str, ...] = Field(default_factory=tuple)
    accepted_issuers: MCPAcceptedIssuers = Field(default=(), exclude_if=_is_empty)
    accepted_scopes: tuple[str, ...] = Field(default_factory=tuple)
    required_scopes: tuple[str, ...] = Field(default_factory=tuple)
    scopes_jwt_field: JwtClaimPath = None
    per_server_oauth_discovery: bool = False
    is_byok: bool = False
    byok_description: list[str] = Field(default=[])
    byok_api_key_help_url: str | None = None
    source_url: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    # OAuth2 flow type.  Defaults to None (interactive / authorization_code).
    # Set to "client_credentials" to enable M2M token fetching.
    oauth2_flow: Literal["client_credentials", "authorization_code"] | None = None
    # Per-user OAuth server-side storage config.
    # token_validation: key-value pairs that must match fields in the OAuth token
    # response (supports dot-notation for nested fields, e.g. "team.enterprise_id").
    # Tokens that fail validation are rejected before storage.
    token_validation: dict[str, object] | None = None
    oauth_identity_binding: MCPOAuthIdentityBinding | None = None
    # Optional TTL override (seconds) for the Redis per-user token cache, capped
    # at the token's expires_in minus the expiry buffer so a cached entry never
    # outlives the token. Defaults to the token's expires_in minus the expiry
    # buffer, or MCP_PER_USER_TOKEN_DEFAULT_TTL when expires_in is absent.
    token_storage_ttl_seconds: int | None = None
    timeout: float | None = None
    # Max concurrent outbound tool calls to this server; excess calls queue.
    # None or a value <= 0 means unlimited.
    max_concurrent_requests: int | None = None
    rpm: int | None = None
    # Resolved short-ID tool prefix when LITELLM_USE_SHORT_MCP_TOOL_PREFIX is
    # enabled.  Set by ``MCPServerManager.assign_unique_short_prefix`` at
    # registration time so that natural-hash collisions between two
    # different ``server_id`` values are bumped deterministically.  Left
    # ``None`` in default-prefix mode.
    short_prefix: str | None = None
    allow_sampling: bool = False
    allow_elicitation: bool = False
    events: MCPServerEventsConfig | None = None
    # () survives a dump: a server whose accounts were all removed still has accounts to refuse by.
    auth_profiles: MCPAuthProfiles | None = Field(default=None, exclude_if=_is_unset)
    auth_profiles_unreadable: bool = Field(default=False, exclude_if=_is_empty)
    model_config = ConfigDict(arbitrary_types_allowed=True)

    def __repr__(self) -> str:
        return (
            f"MCPServer(server_id={self.server_id!r}, name={self.name!r}, "
            f"transport={self.transport!r}, auth_type={self.auth_type!r})"
        )

    def __str__(self) -> str:
        return self.__repr__()

    @property
    def uses_auth_profile(self) -> bool:
        return self.auth_profile_id is not None

    @property
    def effective_authorization_url(self) -> str | None:
        return self.authorization_url or self.configured_authorization_url

    @property
    def effective_token_url(self) -> str | None:
        return self.token_url or self.configured_token_url

    @property
    def effective_registration_url(self) -> str | None:
        return self.registration_url or self.configured_registration_url

    @property
    def needs_registration_discovery(self) -> bool:
        pending: Final = self.upstream_resource_metadata_url is not None and not self.registration_checked
        return not self.client_id and self.effective_registration_url is None and (self.is_dcr_bridge or pending)

    @property
    def has_client_credentials(self) -> bool:
        """True if this server should use the OAuth2 client_credentials (M2M) flow.

        M2M flow must be opted into explicitly via ``oauth2_flow: client_credentials``.
        Having client_id / client_secret / token_url present is NOT sufficient —
        those fields are also used for interactive (authorization_code) OAuth,
        e.g. GitHub Enterprise.  Auto-detecting M2M from field presence was a
        breaking regression introduced with the M2M feature.
        """
        return self.oauth2_flow == "client_credentials"

    @property
    def skip_tool_output_validation(self) -> bool:
        return (self.mcp_info or {}).get("skip_tool_output_validation") is True

    @property
    def resource_uri_match(self) -> MCPResourceURIMatch:
        configured: Final[object] = (self.mcp_info or {}).get("resource_uri_match")
        return "path_only" if configured == "path_only" else "strict"

    @property
    def tools_list_cache_ttl_seconds(self) -> int | None:
        configured: Final[object] = (self.mcp_info or {}).get("tools_list_cache_ttl_seconds")
        return configured if isinstance(configured, int) else None

    @model_validator(mode="after")
    def resolve_protocol_version(self) -> Self:
        if "protocol_version" not in self.model_fields_set and self.mcp_info is not None:
            self.protocol_version = TypeAdapter[MCPUpstreamProtocol](MCPUpstreamProtocol).validate_python(
                self.mcp_info.get("protocol_version", "auto")
            )
        validate_mcp_protocol_transport(self.protocol_version, self.transport)
        return self

    @field_validator("auth_profiles_unreadable")
    @classmethod
    def reject_unreadable_marker_beside_profiles(cls, unreadable: bool, info: ValidationInfo) -> bool:
        if unreadable and info.data.get("auth_profiles"):
            raise ValueError("a server cannot carry readable auth profiles and report its stored ones as unreadable")
        return unreadable

    @model_validator(mode="after")
    def validate_identity_binding_mode(self) -> Self:
        binding: Final = self.oauth_identity_binding
        if binding is not None and (
            error := binding.flow_error(per_user=self.needs_user_oauth_token, delegated=self.delegate_auth_to_upstream)
        ):
            raise ValueError(error)
        return self

    @property
    def needs_user_oauth_token(self) -> bool:
        """True if this is an OAuth2 server that relies on per-user tokens (no client_credentials)."""
        return self.auth_type == MCPAuth.oauth2 and not self.has_client_credentials

    @property
    def is_gateway_managed_oauth2(self) -> bool:
        """True when the gateway itself owns this server's OAuth custody: an ``oauth2`` server
        (interactive authorization_code with gateway-vaulted per-user tokens, or M2M
        client_credentials minted at egress) that has NOT opted into upstream-delegated auth.
        These are the servers the keyless gateway-DCR flow can serve end to end, so the
        per-server 401 challenge and protected-resource metadata advertise the gateway as the
        authorization server for exactly this set. ``true_passthrough``, ``oauth_delegate``,
        DCR-bridge, and token-exchange servers are their own auth types and client-forwarded,
        so they are excluded by construction."""
        return self.auth_type == MCPAuth.oauth2 and not self.delegate_auth_to_upstream

    @property
    def uses_per_server_oauth_relay(self) -> bool:
        """Whether named discovery should advertise the configured per-server OAuth relay."""
        return self.per_server_oauth_discovery and self.auth_type == MCPAuth.oauth2 and not self.has_client_credentials

    @property
    def advertises_gateway_authorization_server(self) -> bool:
        """Whether named discovery should advertise the aggregate gateway authorization server."""
        if self.auth_type == MCPAuth.oauth2:
            return self.is_gateway_managed_oauth2 and not self.uses_per_server_oauth_relay
        if self.auth_type not in (
            None,
            MCPAuth.none,
            MCPAuth.api_key,
            MCPAuth.bearer_token,
            MCPAuth.basic,
            MCPAuth.authorization,
            MCPAuth.token,
            MCPAuth.aws_sigv4,
        ):
            return False
        return not any(
            header.lower() in ("authorization", "x-api-key", "api-key", "apikey")
            for header in (self.extra_headers or ())
        )

    @property
    def is_true_passthrough(self) -> bool:
        """True for the transparent-proxy mode: LiteLLM performs no admission auth and forwards the
        client's ``Authorization`` to the upstream unchanged."""
        return self.auth_type == MCPAuth.true_passthrough

    @property
    def is_oauth_delegate(self) -> bool:
        """True for the delegated-upstream-OAuth mode: LiteLLM still admits the caller (API key / SSO /
        JWT) but forwards the caller's separate upstream ``Authorization`` unchanged, minting nothing."""
        return self.auth_type == MCPAuth.oauth_delegate

    @property
    def is_client_forwarded_token(self) -> bool:
        """True for the two modes whose upstream credential is the caller's own bearer, forwarded
        unchanged: the gateway mints nothing for them and holds no OAuth client identity, so a
        discovered ``authorization_url`` / ``token_url`` enriches only the gateway's own OAuth front
        door and is never a precondition for opening a session."""
        return self.is_true_passthrough or self.is_oauth_delegate

    @property
    def reauthorizes_in_client(self) -> bool:
        """True when a caller can fix an upstream 401 by authenticating again: the client-forwarded
        token modes and gateway-vaulted per-user OAuth."""
        return self.is_client_forwarded_token or (self.is_gateway_managed_oauth2 and self.needs_user_oauth_token)

    @property
    def is_dcr_bridge(self) -> bool:
        """True when this client-forwarded-token server serves the gateway-hosted DCR front door
        (gateway-self protected-resource and authorization-server metadata plus the register,
        authorize, and token relays) instead of relaying the upstream's own OAuth discovery
        verbatim. ``dcr_bridge`` is rejected on every other auth type at create, update, and
        config load, so the mode gate here only defends rows edited outside those paths."""
        return bool(self.dcr_bridge) and self.is_client_forwarded_token

    @property
    def requires_per_user_auth(self) -> bool:
        """
        True if this server requires per-user/per-request authentication.
        This includes:
        - OAuth2 servers without client credentials
        - Servers with auth_type=none but extra_headers configured for auth passthrough

        Health checks should be skipped for these servers since they cannot
        authenticate without user-provided credentials.
        """
        # OAuth2 without client credentials
        if self.needs_user_oauth_token:
            return True

        if self.is_client_forwarded_token:
            return True

        # PAT passthrough: auth_type is none but extra_headers includes auth headers
        if self.auth_type == MCPAuth.none and self.extra_headers:
            auth_header_names: Final = {"authorization", "x-api-key", "api-key", "apikey"}
            return any(h.lower() in auth_header_names for h in self.extra_headers)

        return False

    @property
    def is_oauth_passthrough(self) -> bool:
        """True iff the gateway should transparently forward upstream OAuth
        (discovery + 401s) rather than participating as an authorization
        server itself.

        A server is pass-through for OAuth purposes when ALL three conditions
        hold:
        1. ``auth_type`` is ``None`` or ``MCPAuth.none`` (the gateway does
           not manage OAuth for this server).
        2. ``extra_headers`` includes ``Authorization`` — the admin has
           opted this server into forwarding the client's bearer token
           straight to the upstream MCP server.
        3. ``oauth_passthrough`` is ``True`` — the admin has
           explicitly opted into upstream-delegated OAuth semantics for
           this server. This is the explicit detection flag: without it,
           a server that merely forwards ``Authorization`` (e.g. for
           static bearer tokens or custom auth schemes) keeps the
           pre-PR behavior and is not treated as OAuth pass-through.
           This is deliberately a separate flag from
           ``delegate_auth_to_upstream`` (which is oauth2-only) so enabling
           pass-through here never changes behavior for oauth2 servers.

        This is intentionally narrower than ``requires_per_user_auth``,
        which also covers PATs (``x-api-key``, ``api-key``, ``apikey``).
        Those are static credentials, not OAuth bearer tokens, so they
        must not trigger upstream OAuth discovery or 401 propagation.
        """
        if self.auth_type not in (None, MCPAuth.none):
            return False
        if not self.extra_headers:
            return False
        if self.oauth_passthrough is not True:
            return False
        return any(h.lower() == "authorization" for h in self.extra_headers)


class BuiltinToolServer(MCPServer):
    """A gateway-hosted, tools-only server with no upstream connection."""

    model_config = ConfigDict(frozen=True)
