from __future__ import annotations

import os
import re
from collections.abc import Mapping
from functools import reduce
from itertools import chain
from typing import Final

import httpx2
from fastapi import HTTPException
from pydantic import TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.constants import MCP_CLIENT_TIMEOUT, MCP_NPM_CACHE_DIR, MCP_STDIO_ALLOWED_COMMANDS
from litellm.mcp_client.client import MCPClient, MCPSigV4Auth, strip_auth_scheme
from litellm.proxy._types import MCPTransport, ProxyException, UserAPIKeyAuth
from litellm.proxy.auth import jwt as proxy_jwt
from litellm.proxy.auth.core import proxy_settings
from litellm.proxy.mcp_server.auth_profile_selection import strip_auth_headers
from litellm.proxy.mcp_server.exceptions import MCPUpstreamAuthError
from litellm.proxy.mcp_server.legacy_callbacks import ElicitationCallback, SamplingCallback
from litellm.proxy.mcp_server.lens import BuiltinLensServer, lens_upstream_auth
from litellm.proxy.mcp_server.mcp_debug import record_auth_resolution
from litellm.proxy.mcp_server.oauth2_token_cache import resolve_mcp_auth, resolved_token_header
from litellm.proxy.mcp_server.outbound_credentials import Error, Ok, UpstreamCredentialProvider
from litellm.proxy.mcp_server.outbound_credentials.adapter import (
    prepare_mcp_client,
    raise_public,
    raise_token_exchange_challenge,
    raise_user_oauth_challenge,
    to_server_spec,
    to_subject,
)
from litellm.proxy.mcp_server.outbound_credentials.resolver import resolve_credentials_with_source
from litellm.proxy.mcp_server.outbound_credentials.types import (
    DEFAULT_CREDENTIAL_HEADER,
    AuthorizationCodeConfig,
    AuthResolution,
    ClientCredentialsConfig,
    CredError,
    IdJagConfig,
    PassthroughConfig,
    ServerSpec,
    TokenExchangeConfig,
)
from litellm.proxy.mcp_server.stdio_gate import MCP_STDIO_DISABLED_MESSAGE, is_mcp_stdio_enabled
from litellm.types.mcp import (
    MCPAuth,
    MCPStdioConfig,
    MCPTransportType,
    MCPUpstreamProtocol,
    has_header,
    without_header,
)
from litellm.types.mcp_server.mcp_server_manager import MCPServer


def take_forwarded_authorization(
    headers: dict[str, str] | None,
) -> tuple[str | None, dict[str, str] | None]:
    """Pop the ``Authorization`` value out of ``headers`` (case-insensitive), returning it with the
    remaining headers, so the passthrough resolver arm is the single Authorization source rather than
    the header also riding in ``extra_headers`` (which the resolved auth would then defer to)."""
    if not headers:
        return None, headers
    value: Final = next((v for k, v in headers.items() if k.lower() == "authorization"), None)
    return value, without_header(headers, DEFAULT_CREDENTIAL_HEADER)


def passthrough_token_from_mcp_auth_header(
    mcp_auth_header: str | dict[str, str] | None,
) -> str | None:
    """The caller's per-server upstream credential for a passthrough-mode server, or None.

    Sourced from ``x-mcp-{alias}-authorization`` (string or per-header dict form) or the deprecated
    global ``x-mcp-auth`` fallback. Per-server headers are the multi-server shape: they bind one
    token to one server, so an aggregate scope with several passthrough-mode servers never replays
    a single credential across upstreams. The value is forwarded verbatim, so it must be the full
    header value (e.g. ``Bearer <upstream-token>``)."""
    if isinstance(mcp_auth_header, str):
        return mcp_auth_header or None
    if isinstance(mcp_auth_header, dict):
        return next((v for k, v in mcp_auth_header.items() if k.lower() == "authorization"), None)
    return None


def to_server_spec_fail_closed(server: MCPServer) -> ServerSpec | None:
    """`to_server_spec`, except a half-configured `oauth2_id_jag` server refuses instead of deferring.

    ID-JAG has no v1 arm, so deferring to v1 would let `resolve_mcp_auth` honor a caller x-mcp-*
    override or fall through to the static `authentication_token`, both of which bypass the per-user
    identity assertion the mode promises. That is an operator misconfiguration, not a fallback.
    """
    spec: Final = to_server_spec(server)
    if spec is None and server.auth_type == MCPAuth.oauth2_id_jag:
        raise_public(
            CredError.of_misconfigured(
                "oauth2_id_jag requires token_exchange_endpoint, id_jag_resource_token_endpoint, "
                "client_id, and a client_secret or client_private_key; id_jag_resource_client_* "
                "overrides must set both id_jag_resource_client_id and id_jag_resource_client_secret, or neither. "
                "Refusing to fall back to a static credential."
            )
        )
    return spec


_OBJECTS: Final = TypeAdapter(list[object])
_CLAIMS: Final = TypeAdapter(Mapping[str, object])
_STATIC_AUTHORIZATION_REPLACES_TOKEN: Final = "its static Authorization header replaces the caller's token"
_SCOPES_REQUIRE_ACCEPTED_AUDIENCES: Final = "scope checks require at least one accepted_audiences entry"
_STDIO_ENV_NON_AUTH_HEADER: Final = (
    "its stdio env expands a non-Authorization request header, which cannot be checked as a forwarded token"
)
_NO_JWT_VERIFICATION_KEYS: Final = (
    "no JWT_PUBLIC_KEY_URL, litellm_jwtauth.public_key_url, or litellm_jwtauth.issuers is configured to verify tokens"
)
_NO_JWT_ISSUER_CONFIGURED: Final = "set JWT_ISSUER or litellm_jwtauth.issuers to restrict token issuers"
STDIO_ENV_TEMPLATE_PATTERN: Final = re.compile(r"^\$\{(X-[^}]+)\}$")


def _claim_words(value: object) -> tuple[str, ...]:
    match value:
        case str():
            return tuple(value.split())
        case list():
            return tuple(word for word in _OBJECTS.validate_python(value) if isinstance(word, str))
        case _:
            return ()


def _claim_at(claims: Mapping[str, object], path: str) -> object:
    if path in claims:
        return claims[path]
    *parents, leaf = path.split(".")

    def descend(state: tuple[Mapping[str, object], str], segment: str) -> tuple[Mapping[str, object], str]:
        scope, pending = state
        key: Final = f"{pending}.{segment}" if pending else segment
        nested: Final = scope.get(key)
        return (_CLAIMS.validate_python(nested), "") if isinstance(nested, Mapping) else (scope, key)

    scope, pending = reduce(descend, parents, (claims, ""))
    return scope.get(f"{pending}.{leaf}" if pending else leaf)


def _granted_scopes(claims: Mapping[str, object], scopes_jwt_field: str | None) -> frozenset[str]:
    if not scopes_jwt_field:
        return frozenset(chain.from_iterable(_claim_words(claims.get(claim)) for claim in ("scope", "scp")))
    return frozenset(_claim_words(_claim_at(claims, scopes_jwt_field)))


def _stdio_env_header_placeholders(env: Mapping[str, str] | None) -> tuple[tuple[str, str], ...]:
    if not env:
        return ()
    return tuple(
        (env_key, match.group(1))
        for env_key, env_value in env.items()
        if (match := STDIO_ENV_TEMPLATE_PATTERN.match(env_value.strip()))
    )


def _stdio_has_non_auth_header_env(server: MCPServer) -> bool:
    if server.transport != MCPTransport.stdio:
        return False
    return any(
        header.lower() != DEFAULT_CREDENTIAL_HEADER.lower() for _, header in _stdio_env_header_placeholders(server.env)
    )


async def _check_stdio_forwarded_tokens(
    server: MCPServer,
    forwarded_authorization: str | None,
    passthrough_token: str | None,
) -> None:
    if not checks_forwarded_token(server):
        return
    if _stdio_has_non_auth_header_env(server):
        verbose_proxy_logger.info("MCP server %s refused a forwarded token", server.server_id)
        raise MCPUpstreamAuthError(
            401,
            'Bearer error="invalid_token"',
            server.name,
            server_id=server.server_id,
            local_challenge=True,
        )
    supplied: Final = (forwarded_authorization, passthrough_token)
    for credential in [c for c in supplied if c] or [None]:
        await check_forwarded_token(server, credential)


async def _verified_claims(
    server: MCPServer, credential: str | None
) -> Mapping[str, object] | proxy_jwt.AssertionRejection:
    if has_header(server.static_headers, DEFAULT_CREDENTIAL_HEADER):
        return proxy_jwt.AssertionRejection(reason=_STATIC_AUTHORIZATION_REPLACES_TOKEN)
    if not server.accepted_audiences:
        return proxy_jwt.AssertionRejection(reason=_SCOPES_REQUIRE_ACCEPTED_AUDIENCES)
    scheme, _, token = (credential or "").partition(" ")
    if scheme.lower() != "bearer" or not token:
        return proxy_jwt.AssertionRejection(reason="no bearer token")
    try:
        return await proxy_jwt.verify_bearer_claims(proxy_settings(), token, server.accepted_audiences, ("exp",))
    except ProxyException as exc:
        if str(exc.code) == "503":
            raise HTTPException(status_code=503, detail=exc.message) from exc
        raise


def checks_forwarded_token(server: MCPServer) -> bool:
    return server.is_client_forwarded_token and _sets_claim_checks(server)


def _sets_claim_checks(server: MCPServer) -> bool:
    return bool(server.accepted_audiences or server.accepted_scopes or server.required_scopes)


def _missing_scopes(server: MCPServer, granted: frozenset[str]) -> tuple[str, ...]:
    missing_required: Final = tuple(scope for scope in server.required_scopes if scope not in granted)
    no_accepted_scope: Final = bool(server.accepted_scopes) and granted.isdisjoint(server.accepted_scopes)
    needs_alternative: Final = no_accepted_scope and frozenset(missing_required).isdisjoint(server.accepted_scopes)
    return tuple(dict.fromkeys(missing_required + (server.accepted_scopes[:1] if needs_alternative else ())))


async def _forwarded_token_refusal(server: MCPServer, credential: str | None) -> MCPUpstreamAuthError | None:
    if not checks_forwarded_token(server):
        return None
    verified: Final = await _verified_claims(server, credential)
    if isinstance(verified, proxy_jwt.AssertionRejection):
        verbose_proxy_logger.info("MCP server %s refused a forwarded token", server.server_id)
        return MCPUpstreamAuthError(
            401,
            'Bearer error="invalid_token"',
            server.name,
            server_id=server.server_id,
            local_challenge=True,
        )
    missing: Final = _missing_scopes(server, _granted_scopes(verified, server.scopes_jwt_field))
    if not missing:
        return None
    verbose_proxy_logger.info("MCP server %s refused a forwarded token missing scopes %s", server.server_id, missing)
    return MCPUpstreamAuthError(
        403, None, server.name, required_scope=" ".join(missing), server_id=server.server_id, local_challenge=True
    )


async def check_forwarded_token(server: MCPServer, credential: str | None) -> None:
    if refusal := await _forwarded_token_refusal(server, credential):
        raise refusal


# interface-ok: shared by the OpenAPI tool call and the listing check so both read the same Authorization
def format_byok_openapi_auth_header(mcp_server: MCPServer, mcp_auth_header: str) -> str:
    """The ``Authorization`` an OpenAPI tool call injects for a stored or ``x-mcp-auth`` credential.
    A value that already carries the scheme (the global ``x-mcp-auth`` is a full header) keeps one."""
    if mcp_server.auth_type == MCPAuth.api_key:
        return f"ApiKey {strip_auth_scheme(mcp_auth_header, 'ApiKey')}"
    if mcp_server.auth_type == MCPAuth.basic:
        return f"Basic {strip_auth_scheme(mcp_auth_header, 'Basic')}"
    return f"Bearer {strip_auth_scheme(mcp_auth_header, 'Bearer')}"


async def _check_sent_authorization(server: MCPServer, client: MCPClient, openapi_injected: str | None) -> None:
    if not checks_forwarded_token(server):
        return
    sent: Final = (
        [openapi_injected]
        if openapi_injected
        else (await client.prepare_request_auth()).headers.get_list("authorization")
    )
    for credential in sent or [None]:
        await check_forwarded_token(server, credential)


def _has_nonempty_url_list(value: object) -> bool:
    return isinstance(value, str) and any(url.strip() for url in value.split(","))


def _has_jwt_verification_keys() -> bool:
    from litellm.proxy import proxy_server  # noqa: PLC0415  # proxy_server imports mcp_server_manager

    if _has_nonempty_url_list(os.getenv("JWT_PUBLIC_KEY_URL")):
        return True
    jwtauth: Final = proxy_server.litellm_jwtauth
    if _has_nonempty_url_list(jwtauth.public_key_url) or bool(jwtauth.issuers):
        return True
    raw_jwtauth: Final = proxy_server.current_general_settings().get("litellm_jwtauth")
    if isinstance(raw_jwtauth, Mapping):
        config: Final = _CLAIMS.validate_python(raw_jwtauth)
        if _has_nonempty_url_list(config.get("public_key_url")) or bool(config.get("issuers")):
            return True
    return False


def warn_if_claims_unenforced(server: MCPServer) -> None:
    if not _sets_claim_checks(server):
        return
    if not server.is_client_forwarded_token:
        verbose_proxy_logger.warning(
            "MCP server %s ignores its audience and scope checks: they apply only to true_passthrough and "
            "oauth_delegate servers",
            server.name,
        )
    elif has_header(server.static_headers, DEFAULT_CREDENTIAL_HEADER):
        verbose_proxy_logger.warning(
            "MCP server %s refuses every call: %s, so its audience and scope checks cannot run",
            server.name,
            _STATIC_AUTHORIZATION_REPLACES_TOKEN,
        )
    elif not server.accepted_audiences:
        verbose_proxy_logger.warning(
            "MCP server %s refuses every call: %s",
            server.name,
            _SCOPES_REQUIRE_ACCEPTED_AUDIENCES,
        )
    elif _stdio_has_non_auth_header_env(server):
        verbose_proxy_logger.warning(
            "MCP server %s refuses every call: %s",
            server.name,
            _STDIO_ENV_NON_AUTH_HEADER,
        )
    elif not _has_jwt_verification_keys():
        verbose_proxy_logger.warning(
            "MCP server %s refuses every call: %s",
            server.name,
            _NO_JWT_VERIFICATION_KEYS,
        )
    elif not proxy_jwt.has_configured_issuer():
        verbose_proxy_logger.warning(
            "MCP server %s checks forwarded token claims without a configured issuer: %s",
            server.name,
            _NO_JWT_ISSUER_CONFIGURED,
        )


async def resolve_upstream_auth(
    *,
    server: MCPServer,
    spec: ServerSpec,
    root_path: str,
    provider: UpstreamCredentialProvider,
    subject_token: str | None,
    user_api_key_auth: UserAPIKeyAuth | None,
    extra_headers: dict[str, str] | None,
) -> tuple[httpx2.Auth | None, dict[str, str] | None]:
    """Resolve a v2-owned server's upstream credential into ``(resolved_auth, extra_headers)``.

    On a missing/rejected per-user credential this raises the mode's discovery challenge
    (authorization_code's browser-OAuth 401, token_exchange's RFC 9728 challenge) or maps any
    other ``CredError`` onto its public HTTP status; it never returns an error as a value.
    """
    await check_forwarded_token(server, subject_token)
    match await resolve_credentials_with_source(provider, to_subject(user_api_key_auth, subject_token), spec):
        case Ok(credential):
            auth: Final = credential.auth
            # NoOpAuth has no header_name and so never conflicts.
            header_name: Final[str | None] = getattr(auth, "header_name", None)
            if server.uses_auth_profile:
                cleaned_headers: Final = (
                    dict(strip_auth_headers(extra_headers, server, extra_stripped=header_name))
                    if extra_headers
                    else extra_headers
                )
                record_auth_resolution(server.server_id, credential.source)
                return auth, cleaned_headers or None
            if header_name is None or not extra_headers:
                source: Final = (
                    AuthResolution.extra_headers
                    if credential.source == AuthResolution.no_auth and extra_headers
                    else credential.source
                )
                record_auth_resolution(server.server_id, source)
                return auth, extra_headers
            if not has_header(extra_headers, header_name):
                record_auth_resolution(server.server_id, credential.source)
                return auth, extra_headers
            if isinstance(
                spec.config,
                (TokenExchangeConfig, AuthorizationCodeConfig, IdJagConfig, ClientCredentialsConfig),
            ):
                # The resolver owns the credential here (token_exchange's exchanged token,
                # authorization_code's stored token, id_jag's minted assertion,
                # client_credentials' gateway-minted M2M token). It is authoritative: a
                # guardrail such as MCPJWTSigner, static_headers, or any other injected
                # Authorization must NOT shadow it (otherwise the upstream gets e.g. the
                # signer's JWT instead of the minted token and rejects it, and for M2M the
                # one-shot 401 refetch is lost with it). Drop only the header the resolved
                # credential is about to occupy, so a static credential the operator aimed at a
                # DIFFERENT header still reaches upstream.
                record_auth_resolution(server.server_id, credential.source)
                return auth, without_header(extra_headers, header_name)
            # Other modes: an Authorization already supplied via extra_headers (a forwarded caller
            # header or static_headers) is intentional and wins; v1 applies those last.
            record_auth_resolution(server.server_id, AuthResolution.extra_headers)
            return None, extra_headers
        case Error(err):
            record_auth_resolution(server.server_id, AuthResolution.failed)
            if err.tag == "unauthorized" and isinstance(spec.config, AuthorizationCodeConfig):
                # authorization_code's missing per-user token -> the per-server browser-OAuth
                # challenge, built here where the full MCPServer is in hand.
                raise_user_oauth_challenge(server, root_path=root_path)
            if err.tag == "unauthorized" and isinstance(spec.config, TokenExchangeConfig):
                # token_exchange (OBO): a missing/rejected subject token -> the RFC 9728 challenge
                # pointing at the IdP the client must SSO with to obtain one, rather than an opaque
                # 401. No gateway-side browser flow. An IdP step-up rejection (Entra Conditional
                # Access) threads its claims blob into the challenge for the client to satisfy.
                raise_token_exchange_challenge(
                    server,
                    root_path=root_path,
                    claims=err.unauthorized.claims,
                )
            raise_public(err)


def _stdio_config(server: MCPServer, stdio_env: dict[str, str] | None) -> MCPStdioConfig | None:
    if not is_mcp_stdio_enabled():
        raise HTTPException(status_code=403, detail=MCP_STDIO_DISABLED_MESSAGE)
    if server.command:
        command: Final = os.path.basename(server.command)
        lowercase: Final = command.lower()
        normalized: Final = next(
            (
                lowercase.removesuffix(suffix)
                for suffix in (".exe", ".cmd", ".bat", ".com")
                if lowercase.endswith(suffix)
            ),
            lowercase,
        )
        if command not in MCP_STDIO_ALLOWED_COMMANDS and normalized not in MCP_STDIO_ALLOWED_COMMANDS:
            raise HTTPException(
                status_code=403,
                detail=f"MCP stdio command '{server.command}' is not in the allowlist ({sorted(MCP_STDIO_ALLOWED_COMMANDS)}). "
                "Add it to LITELLM_MCP_STDIO_EXTRA_COMMANDS to allow this command.",
            )
    if not server.command or server.args is None:
        return None
    environment: Final = stdio_env if stdio_env is not None else server.env
    return MCPStdioConfig(
        command=server.command,
        args=server.args,
        env={"NPM_CONFIG_CACHE": MCP_NPM_CACHE_DIR, **environment} if environment is not None else None,
    )


async def prepare_upstream_client(
    server: MCPServer,
    *,
    provider: UpstreamCredentialProvider,
    root_path: str,
    mcp_auth_header: str | dict[str, str] | None = None,
    extra_headers: dict[str, str] | None = None,
    stdio_env: dict[str, str] | None = None,
    subject_token: str | None = None,
    user_api_key_auth: UserAPIKeyAuth | None = None,
    protocol_version: MCPUpstreamProtocol,
    sampling_callback: SamplingCallback | None = None,
    elicitation_callback: ElicitationCallback | None = None,
    upstream_transport: httpx2.AsyncBaseTransport | None = None,
    for_tool_listing: bool = False,
) -> MCPClient:
    if isinstance(server, BuiltinLensServer):
        auth: Final = await lens_upstream_auth(server, user_api_key_auth)
        record_auth_resolution(server.server_id, AuthResolution.per_request_header)
        return MCPClient(
            server_url=server.url or "",
            transport_type=MCPTransport.http,
            protocol_version=protocol_version,
            resolved_auth=auth,
            upstream_transport=upstream_transport,
        )
    transport: Final[MCPTransportType] = server.transport or MCPTransport.sse
    server_spec: Final = None if transport == MCPTransport.stdio else to_server_spec_fail_closed(server)
    spec: Final = (
        None
        if server_spec is not None
        and mcp_auth_header
        and not server.uses_auth_profile
        and not isinstance(
            server_spec.config, (AuthorizationCodeConfig, IdJagConfig, PassthroughConfig, TokenExchangeConfig)
        )
        else server_spec
    )
    auth_value: Final = await resolve_mcp_auth(server, mcp_auth_header) if spec is None else None
    auth_header_name: Final = resolved_token_header(server, mcp_auth_header) if spec is None else None
    timeout: Final = server.timeout if server.timeout is not None else MCP_CLIENT_TIMEOUT
    if transport == MCPTransport.stdio:
        await _check_stdio_forwarded_tokens(
            server,
            take_forwarded_authorization(extra_headers)[0],
            passthrough_token_from_mcp_auth_header(mcp_auth_header),
        )
        config: Final = _stdio_config(server, stdio_env)
        record_auth_resolution(server.server_id, AuthResolution.not_applicable)
        return MCPClient(
            server_url="",
            transport_type=transport,
            protocol_version=protocol_version,
            skip_tool_output_validation=server.skip_tool_output_validation,
            auth_type=server.auth_type,
            auth_value=auth_value,
            timeout=timeout,
            stdio_config=config,
            extra_headers=extra_headers,
            sampling_callback=sampling_callback,
            elicitation_callback=elicitation_callback,
        )
    if spec is not None:
        inbound_token, forwarded_headers = (
            take_forwarded_authorization(extra_headers)
            if isinstance(spec.config, PassthroughConfig)
            else (subject_token, extra_headers)
        )
        per_server_token: Final = (
            passthrough_token_from_mcp_auth_header(mcp_auth_header)
            if isinstance(spec.config, PassthroughConfig)
            else None
        )
        resolved_auth, resolved_headers = await resolve_upstream_auth(
            server=server,
            spec=spec,
            provider=provider,
            root_path=root_path,
            subject_token=per_server_token if per_server_token is not None else inbound_token,
            user_api_key_auth=user_api_key_auth,
            extra_headers=forwarded_headers,
        )
        return await prepare_mcp_client(
            server,
            MCPClient(
                server_url=server.url or "",
                transport_type=transport,
                protocol_version=protocol_version,
                skip_tool_output_validation=server.skip_tool_output_validation,
                upstream_transport=upstream_transport,
                auth_type=server.auth_type,
                timeout=timeout,
                extra_headers=resolved_headers,
                resolved_auth=resolved_auth,
                sampling_callback=sampling_callback,
                elicitation_callback=elicitation_callback,
            ),
            for_tool_listing=for_tool_listing,
        )
    aws_auth: Final = (
        MCPSigV4Auth(
            aws_access_key_id=server.aws_access_key_id,
            aws_secret_access_key=server.aws_secret_access_key,
            aws_session_token=server.aws_session_token,
            aws_region_name=server.aws_region_name,
            aws_service_name=server.aws_service_name,
            aws_role_name=server.aws_role_name,
            aws_session_name=server.aws_session_name,
        )
        if server.auth_type == MCPAuth.aws_sigv4
        else None
    )
    source: Final = (
        AuthResolution.aws_sigv4
        if aws_auth is not None
        else AuthResolution.extra_headers
        if extra_headers and has_header(extra_headers, auth_header_name or "Authorization")
        else AuthResolution.per_request_header
        if mcp_auth_header
        else AuthResolution.static_token
        if auth_value
        else AuthResolution.extra_headers
        if extra_headers
        else AuthResolution.no_auth
    )
    client: Final = MCPClient(
        server_url=server.url or "",
        transport_type=transport,
        protocol_version=protocol_version,
        skip_tool_output_validation=server.skip_tool_output_validation,
        upstream_transport=upstream_transport,
        auth_type=server.auth_type,
        auth_value=auth_value,
        auth_header_name=auth_header_name,
        timeout=timeout,
        extra_headers=extra_headers,
        aws_auth=aws_auth,
        sampling_callback=sampling_callback,
        elicitation_callback=elicitation_callback,
    )
    openapi_injected: Final = (
        None
        if not (server.spec_path and for_tool_listing)
        else format_byok_openapi_auth_header(server, mcp_auth_header)
        if isinstance(mcp_auth_header, str) and mcp_auth_header
        else passthrough_token_from_mcp_auth_header(mcp_auth_header)
    )
    await _check_sent_authorization(server, client, openapi_injected)
    record_auth_resolution(server.server_id, source)
    return await prepare_mcp_client(server, client, for_tool_listing=for_tool_listing)
