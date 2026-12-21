"""
Claude Code gateway protocol.

Implements the wire contract the Claude Code CLI uses to talk to a gateway:
OAuth 2.0 device-authorization sign-in (RFC 8414 / RFC 8628) with a rotating
refresh token (RFC 6749 section 6) and RFC 7009 revocation for sign-out, inference
via the Anthropic Messages API, managed settings, and OTLP telemetry ingestion. See
https://code.claude.com/docs/en/claude-apps-gateway.

Everything lives under the ``/claude_code_gateway`` base so operators point
Claude Code at ``https://<proxy-host>/claude_code_gateway`` via ``/login``. The
device flow reuses the proxy's existing SSO login machinery: the browser leg is
served by ``/sso/key/generate`` and the shared ``cli_sso_session_cache`` flow,
so the bearer token minted here is the same session JWT the LiteLLM CLI uses and
is accepted by every bearer-authenticated proxy route. The refresh token is the
MCP gateway's sealed session refresh token bound to a fixed client id, so a renewal
re-mints that JWT from the live user row and shares the DCR flow's single-use record.
"""

import hashlib
import json
import secrets
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Annotated, Final

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from pydantic import Field, TypeAdapter, ValidationError

from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm.caching.dual_cache import DualCache
from litellm.constants import (
    CLI_JWT_EXPIRATION_HOURS,
    CLI_SSO_SESSION_TTL_SECONDS,
    LITELLM_CLI_SOURCE_IDENTIFIER,
)
from litellm.proxy._types import (
    CLAUDE_CODE_GATEWAY_PREFIX,
    CLI_SSO_AUTO_ENROLL,
    CLI_SSO_DEFAULT_TEAM_ID,
    LiteLLM_UserTable,
    LitellmUserRoles,
    UserAPIKeyAuth,
)
from litellm.proxy.anthropic_endpoints.endpoints import anthropic_response, count_tokens
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.http_parsing_utils import (  # noqa: F401  # legacy module exports
    _safe_set_request_parsed_body,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    safe_set_request_parsed_body,
)
from litellm.proxy.management_endpoints.sso_helper_utils import CLI_SSO_SESSIONS_TARGET
from litellm.proxy.management_endpoints.ui_sso import (
    CLI_SSO_BROWSER_TEAM_CHOICE,
    CLI_SSO_CHOSEN_TEAM_ID,
    CliSsoTeamDetail,
    cli_sso_default_team_access_message,
    resolve_claude_sso_team,
)
from litellm.proxy.mcp_server.gateway_dcr_flow import (
    PROXY_API_AUDIENCE,
    MintedProxyCredential,
    MintProxyCredential,
    SessionSigning,
    proxy_credential_response,
    refresh_proxy_credential,
    resolve_session_signing,
    revoke_session_refresh_token,
)
from litellm.proxy.mcp_server.oauth_utils import TOKEN_NO_CACHE_HEADERS
from litellm.proxy.mcp_server.outbound_credentials.session_token import SessionPrincipal
from litellm.proxy.proxy_server import model_list
from litellm.proxy.route_metadata import RouteCategory, route_category
from litellm.types.llms.base import LiteLLMBaseModel

CLAUDE_CODE_CLIENT_ID: Final = "claude_code"
_DEVICE_CODE_GRANT: Final = "urn:ietf:params:oauth:grant-type:device_code"
_REFRESH_TOKEN_GRANT: Final = "refresh_token"
_DEVICE_CODE_SEPARATOR: Final = "."
_DEVICE_POLL_INTERVAL_SECONDS: Final = 5
_SECONDS_PER_HOUR: Final = 3600
_MANAGED_SETTINGS_ADAPTER: Final = TypeAdapter(dict[str, object])
_NO_SETTINGS: Final[Mapping[str, object]] = MappingProxyType({})
_POST_ONLY: Final = ["POST"]


class _GatewaySessionData(LiteLLMBaseModel):
    user_id: str
    user_role: LitellmUserRoles
    models: list[str] = Field(default_factory=list)
    teams: tuple[str, ...] = ()
    team_details: object | None = None


@dataclass(frozen=True, slots=True)
class _GatewayLogin:
    user_info: LiteLLM_UserTable
    team_id: str | None
    team: CliSsoTeamDetail


class _OAuthErrorBody(LiteLLMBaseModel):
    error: str
    error_description: str | None = None


class _AuthorizationServerMetadata(LiteLLMBaseModel):
    issuer: str
    device_authorization_endpoint: str
    token_endpoint: str
    revocation_endpoint: str
    grant_types_supported: tuple[str, ...]


class _DeviceAuthorizationBody(LiteLLMBaseModel):
    device_code: str
    user_code: str
    verification_uri: str
    verification_uri_complete: str | None = None
    expires_in: int
    interval: int


class _ManagedSettingsBody(LiteLLMBaseModel):
    uuid: str
    checksum: str
    settings: dict[str, object]


def _general_settings() -> Mapping[str, object]:
    from litellm.proxy.proxy_server import general_settings

    return general_settings or _NO_SETTINGS


def _is_gateway_enabled() -> bool:
    return bool(_general_settings().get("enable_claude_code_gateway", False))


def ensure_gateway_enabled() -> None:
    from fastapi import HTTPException

    if not _is_gateway_enabled():
        raise HTTPException(status_code=404, detail="Claude Code gateway is not enabled")


def _managed_settings() -> dict[str, object] | None:
    settings: Final[object] = _general_settings().get("claude_code_gateway_managed_settings")
    if not isinstance(settings, dict):
        return None
    return _MANAGED_SETTINGS_ADAPTER.validate_python(settings)


@dataclass(frozen=True, slots=True)
class _OAuthError:
    status_code: int
    error: str
    description: str | None = None


def _oauth_error_response(err: _OAuthError) -> JSONResponse:
    body: Final = _OAuthErrorBody(error=err.error, error_description=err.description)
    return JSONResponse(status_code=err.status_code, content=body.model_dump(exclude_none=True))


router: Final = APIRouter(
    prefix=CLAUDE_CODE_GATEWAY_PREFIX,
    tags=["Claude Code gateway"],
)
_GATEWAY_ENABLED: Final = (Depends(ensure_gateway_enabled),)
_AUTHENTICATED: Final = (Depends(user_api_key_auth),)

router.add_api_route(
    "/v1/models",
    model_list,
    methods=["GET"],
    dependencies=_GATEWAY_ENABLED,
    include_in_schema=False,
)
router.add_api_route(
    "/v1/messages",
    anthropic_response,
    methods=_POST_ONLY,
    dependencies=_GATEWAY_ENABLED,
    include_in_schema=False,
)
router.add_api_route(
    "/v1/messages/count_tokens",
    count_tokens,
    methods=_POST_ONLY,
    dependencies=_GATEWAY_ENABLED,
    include_in_schema=False,
)


@router.get(
    "/.well-known/oauth-authorization-server",
    openapi_extra=route_category(RouteCategory.AUTH),
    include_in_schema=False,
)
async def oauth_authorization_server(request: Request) -> JSONResponse:
    if not _is_gateway_enabled():
        return _oauth_error_response(_OAuthError(status_code=404, error="not_found"))

    from litellm.proxy.utils import get_custom_url

    request_base_url: Final = str(request.base_url)
    metadata: Final = _AuthorizationServerMetadata(
        issuer=get_custom_url(request_base_url=request_base_url, route="claude_code_gateway"),
        device_authorization_endpoint=get_custom_url(
            request_base_url=request_base_url, route="claude_code_gateway/oauth/device_authorization"
        ),
        token_endpoint=get_custom_url(request_base_url=request_base_url, route="claude_code_gateway/oauth/token"),
        revocation_endpoint=get_custom_url(request_base_url=request_base_url, route="claude_code_gateway/oauth/revoke"),
        grant_types_supported=(_DEVICE_CODE_GRANT, _REFRESH_TOKEN_GRANT),
    )
    return JSONResponse(content=metadata.model_dump())


@router.post("/oauth/device_authorization", openapi_extra=route_category(RouteCategory.AUTH), include_in_schema=False)
async def device_authorization(request: Request) -> JSONResponse:
    from urllib.parse import urlencode

    from litellm.proxy.management_endpoints.ui_sso import (
        _check_cli_sso_start_rate_limit,  # pyright: ignore[reportPrivateUsage]  # shared device-flow helper
        _cli_sso_verification_uri_complete_enabled,  # pyright: ignore[reportPrivateUsage]  # shared device-flow helper
        _generate_cli_sso_user_code,  # pyright: ignore[reportPrivateUsage]  # shared device-flow helper
        _hash_cli_sso_secret,  # pyright: ignore[reportPrivateUsage]  # shared device-flow helper
        _normalize_cli_sso_user_code,  # pyright: ignore[reportPrivateUsage]  # shared device-flow helper
        _set_cli_sso_flow,  # pyright: ignore[reportPrivateUsage]  # shared device-flow helper
    )
    from litellm.proxy.proxy_server import cli_sso_session_cache, proxy_config
    from litellm.proxy.utils import get_custom_url

    if not _is_gateway_enabled():
        return _oauth_error_response(_OAuthError(status_code=404, error="not_found"))

    _check_cli_sso_start_rate_limit(
        request=request,
        cache=cli_sso_session_cache,
        use_x_forwarded_for=bool(_general_settings().get("use_x_forwarded_for", False)),
    )

    login_id: Final = f"cli-{secrets.token_urlsafe(24)}"
    poll_secret: Final = secrets.token_urlsafe(32)
    user_code: Final = _generate_cli_sso_user_code()
    gateway_settings: Final = proxy_config.claude_code_gateway
    flow: Final = {
        "poll_secret_hash": _hash_cli_sso_secret(poll_secret),
        "user_code_hash": _hash_cli_sso_secret(_normalize_cli_sso_user_code(user_code)),
        "sso_complete": False,
        "user_code_verified": False,
        "session_data": None,
        CLI_SSO_BROWSER_TEAM_CHOICE: True,
        **(
            {
                CLI_SSO_DEFAULT_TEAM_ID: gateway_settings.default_team_id,
                CLI_SSO_AUTO_ENROLL: gateway_settings.auto_enroll,
            }
            if gateway_settings.default_team_id is not None
            else {}
        ),
    }
    _set_cli_sso_flow(login_id=login_id, cache=cli_sso_session_cache, flow=flow)

    request_base_url: Final = str(request.base_url)
    verification_uri: Final = get_custom_url(request_base_url=request_base_url, route="sso/key/generate")
    query: Final = MappingProxyType({"source": LITELLM_CLI_SOURCE_IDENTIFIER, "key": login_id})
    body: Final = _DeviceAuthorizationBody(
        device_code=f"{login_id}{_DEVICE_CODE_SEPARATOR}{poll_secret}",
        user_code=user_code,
        verification_uri=f"{verification_uri}?{urlencode(query)}",
        verification_uri_complete=(
            f"{verification_uri}?{urlencode(MappingProxyType({**query, 'user_code': user_code}))}"
            if _cli_sso_verification_uri_complete_enabled()
            else None
        ),
        expires_in=CLI_SSO_SESSION_TTL_SECONDS,
        interval=_DEVICE_POLL_INTERVAL_SECONDS,
    )
    return JSONResponse(content=body.model_dump(exclude_none=True))


def _validate_login(flow: Mapping[str, object]) -> _GatewayLogin | _OAuthError:
    from litellm.proxy.management_endpoints.ui_sso import selected_cli_sso_team_detail

    try:
        session_data: Final = _GatewaySessionData.model_validate(flow.get("session_data"))
    except ValidationError as err:
        verbose_proxy_logger.warning("Claude Code gateway login session is malformed: %s", err)
        return _OAuthError(
            status_code=400, error="invalid_grant", description="The login session is malformed; sign in again"
        )

    chosen: Final = flow.get(CLI_SSO_CHOSEN_TEAM_ID)
    chosen_team_id: Final = chosen if isinstance(chosen, str) else None
    default_team_id: Final = flow.get(CLI_SSO_DEFAULT_TEAM_ID)
    if default_team_id is not None:
        if not isinstance(default_team_id, str):
            return _OAuthError(status_code=400, error="invalid_grant", description="Start a new Claude gateway sign-in")
        if default_team_id not in session_data.teams or chosen_team_id != default_team_id:
            return _OAuthError(
                status_code=400,
                error="invalid_grant",
                description=cli_sso_default_team_access_message(default_team_id),
            )
    if chosen_team_id is not None and chosen_team_id not in session_data.teams:
        return _OAuthError(
            status_code=400,
            error="invalid_grant",
            description="The team picked at sign-in is no longer one of your teams; sign in again",
        )
    team_id: Final = chosen_team_id or next(iter(session_data.teams), None)
    selected_team: Final = selected_cli_sso_team_detail(team_details=session_data.team_details, team_id=team_id)
    if selected_team is None:
        return _OAuthError(
            status_code=400,
            error="invalid_grant",
            description=f"Could not resolve the model grants for team {team_id}; sign in again",
        )

    user_info: Final = LiteLLM_UserTable(
        user_id=session_data.user_id,
        user_role=session_data.user_role.value,
        models=session_data.models,
    )
    return _GatewayLogin(user_info=user_info, team_id=team_id, team=selected_team)


async def _verify_default_team_membership(login: _GatewayLogin, default_team_id: object) -> _GatewayLogin | _OAuthError:
    from litellm.proxy.proxy_server import prisma_client

    if not isinstance(default_team_id, str):
        return login
    if prisma_client is None:
        return _OAuthError(status_code=503, error="temporarily_unavailable")
    try:
        team: Final = await resolve_claude_sso_team(
            prisma_client=prisma_client, user_id=login.user_info.user_id, team_id=default_team_id
        )
    except HTTPException:
        return _OAuthError(status_code=503, error="temporarily_unavailable")
    if team is None:
        return _OAuthError(
            status_code=400, error="invalid_grant", description=cli_sso_default_team_access_message(default_team_id)
        )
    return _GatewayLogin(user_info=login.user_info, team_id=default_team_id, team=team)


def _mint_access_token(login: _GatewayLogin) -> str:
    from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken

    return ExperimentalUIJWTToken.get_cli_jwt_auth_token(
        user_info=login.user_info,
        team_id=login.team_id,
        team_alias=login.team.team_alias,
        team_models=login.team.team_models,
        team_model_aliases=login.team.team_model_aliases,
        max_budget=None,
    )


def _session_only_credential(login: _GatewayLogin) -> Response:
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "access_token": _mint_access_token(login),
            "token_type": "Bearer",
            "expires_in": CLI_JWT_EXPIRATION_HOURS * _SECONDS_PER_HOUR,
        },
        headers=TOKEN_NO_CACHE_HEADERS,
    )


def _renewable_credential(login: _GatewayLogin, signing: SessionSigning) -> Response:
    user_id: Final = login.user_info.user_id
    return proxy_credential_response(
        MintedProxyCredential(
            key=_mint_access_token(login),
            expires_in=CLI_JWT_EXPIRATION_HOURS * _SECONDS_PER_HOUR,
            user_id=user_id,
            team_id=login.team_id,
        ),
        SessionPrincipal(
            user_id=user_id, client_id=CLAUDE_CODE_CLIENT_ID, audience=PROXY_API_AUDIENCE, team_id=login.team_id
        ),
        signing,
    )


@with_service_target(CLI_SSO_SESSIONS_TARGET)
async def _claim_device_code(login_id: str, cache: DualCache) -> bool:
    from litellm.proxy.management_endpoints.ui_sso import (
        _get_cli_sso_flow_cache_key,  # pyright: ignore[reportPrivateUsage]  # shared device-flow helper
    )

    claims: Final = await cache.async_increment_cache(
        key=f"{_get_cli_sso_flow_cache_key(login_id)}:claimed",
        value=1,
        ttl=CLI_SSO_SESSION_TTL_SECONDS,
    )
    return claims == 1


def _proxy_credential_minter() -> MintProxyCredential:
    from litellm.proxy.mcp_server.proxy_api_credentials import mint_proxy_credential

    return mint_proxy_credential


@with_service_target(CLI_SSO_SESSIONS_TARGET)
async def _handle_device_code_grant(device_code: str | None) -> Response:
    from litellm.proxy.management_endpoints.ui_sso import (
        _get_cli_sso_flow_cache_key,  # pyright: ignore[reportPrivateUsage]  # shared device-flow helper
        _get_cli_sso_flow_or_raise,  # pyright: ignore[reportPrivateUsage]  # shared device-flow helper
        _verify_cli_sso_poll_secret,  # pyright: ignore[reportPrivateUsage]  # shared device-flow helper
    )
    from litellm.proxy.proxy_server import cli_sso_session_cache, master_key, proxy_config

    if not device_code:
        return _oauth_error_response(
            _OAuthError(status_code=400, error="invalid_request", description="device_code is required")
        )

    login_id, _, poll_secret = device_code.partition(_DEVICE_CODE_SEPARATOR)
    try:
        flow: Final = _get_cli_sso_flow_or_raise(login_id=login_id, cache=cli_sso_session_cache)
    except HTTPException:
        return _oauth_error_response(_OAuthError(status_code=400, error="expired_token"))

    if not _verify_cli_sso_poll_secret(flow, poll_secret):
        return _oauth_error_response(_OAuthError(status_code=400, error="expired_token"))

    if proxy_config.claude_code_gateway.default_team_id is not None and flow.get(CLI_SSO_DEFAULT_TEAM_ID) is None:
        return _oauth_error_response(
            _OAuthError(status_code=400, error="invalid_grant", description="Start a new Claude gateway sign-in")
        )

    if not flow.get("sso_complete") or not flow.get("user_code_verified"):
        return _oauth_error_response(_OAuthError(status_code=400, error="authorization_pending"))

    cached_login: Final = _validate_login(flow)
    if isinstance(cached_login, _OAuthError):
        return _oauth_error_response(cached_login)

    login: Final = await _verify_default_team_membership(cached_login, flow.get(CLI_SSO_DEFAULT_TEAM_ID))
    if isinstance(login, _OAuthError):
        return _oauth_error_response(login)

    signing: Final = resolve_session_signing(master_key, f"{CLAUDE_CODE_CLIENT_ID} token grant")
    credential: Final = (
        _session_only_credential(login) if isinstance(signing, Response) else _renewable_credential(login, signing)
    )
    if credential.status_code != status.HTTP_200_OK:
        return credential
    if not await _claim_device_code(login_id, cli_sso_session_cache):
        return _oauth_error_response(_OAuthError(status_code=400, error="expired_token"))

    await cli_sso_session_cache.async_delete_cache(key=_get_cli_sso_flow_cache_key(login_id))
    return credential


@router.post("/oauth/token", openapi_extra=route_category(RouteCategory.AUTH), include_in_schema=False)
async def oauth_token(
    request: Request, mint_proxy_credential: Annotated[MintProxyCredential, Depends(_proxy_credential_minter)]
) -> Response:
    if not _is_gateway_enabled():
        return _oauth_error_response(_OAuthError(status_code=404, error="not_found"))

    form: Final = await request.form()
    grant_type: Final = form.get("grant_type")

    if grant_type == _DEVICE_CODE_GRANT:
        device_code: Final = form.get("device_code")
        return await _handle_device_code_grant(device_code if isinstance(device_code, str) else None)

    if grant_type == _REFRESH_TOKEN_GRANT:
        from litellm.proxy.proxy_server import master_key, mcp_state_cache

        refresh_token: Final = form.get("refresh_token")
        return await refresh_proxy_credential(
            refresh_token=refresh_token if isinstance(refresh_token, str) else None,
            client_id=CLAUDE_CODE_CLIENT_ID,
            master_key=master_key,
            cache=mcp_state_cache,
            mint_proxy_credential=mint_proxy_credential,
        )

    return _oauth_error_response(
        _OAuthError(
            status_code=400, error="unsupported_grant_type", description=f"Unsupported grant_type: {grant_type}"
        )
    )


@router.post("/oauth/revoke", openapi_extra=route_category(RouteCategory.AUTH), include_in_schema=False)
async def oauth_revoke(request: Request) -> Response:
    if not _is_gateway_enabled():
        return _oauth_error_response(_OAuthError(status_code=404, error="not_found"))

    from litellm.proxy.proxy_server import master_key, mcp_state_cache

    form: Final = await request.form()
    token: Final = form.get("token")
    if not isinstance(token, str) or not token:
        return _oauth_error_response(
            _OAuthError(status_code=400, error="invalid_request", description="token is required")
        )
    return await revoke_session_refresh_token(
        token=token, client_id=CLAUDE_CODE_CLIENT_ID, master_key=master_key, cache=mcp_state_cache
    )


@dataclass(frozen=True, slots=True)
class _ResolvedManagedSettings:
    settings: Mapping[str, object]
    layers_applied: tuple[str, ...]


_HEX_CHARS: Final = frozenset("0123456789abcdef")


def _safe_key_hash(api_key: str | None) -> str | None:
    if not api_key:
        return None
    if len(api_key) == 64 and all(ch in _HEX_CHARS for ch in api_key):
        return api_key
    return "sha256:" + hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def _log_managed_settings_fetch(
    *,
    user_api_key_dict: UserAPIKeyAuth | None,
    policy_checksum: str,
    layers_applied: tuple[str, ...],
    status_code: int,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.agent_policies.fleet import schedule_fetch_state_write

    caller: Final = user_api_key_dict if isinstance(user_api_key_dict, UserAPIKeyAuth) else None
    key_hash: Final = _safe_key_hash(caller.api_key if caller is not None else None)
    event: Final[Mapping[str, object]] = {
        "key_hash": key_hash,
        "key_alias": caller.key_alias if caller is not None else None,
        "user_id": caller.user_id if caller is not None else None,
        "team_id": caller.team_id if caller is not None else None,
        "org_id": caller.org_id if caller is not None else None,
        "policy_checksum": policy_checksum,
        "layers_applied": list(layers_applied),
        "status_code": status_code,
    }
    verbose_proxy_logger.info("claude_code_gateway.managed_settings.fetch %s", json.dumps(event, sort_keys=True))
    schedule_fetch_state_write(
        proxy_server.prisma_client,
        key_hash=key_hash,
        harness="claude_code",
        policy_checksum=policy_checksum,
        layers_applied=layers_applied,
        status_code=status_code,
        key_alias=caller.key_alias if caller is not None else None,
        user_id=caller.user_id if caller is not None else None,
        team_id=caller.team_id if caller is not None else None,
        org_id=caller.org_id if caller is not None else None,
    )


async def _resolve_managed_settings(
    user_api_key_dict: UserAPIKeyAuth | None,
) -> _ResolvedManagedSettings | None:
    from litellm.proxy import proxy_server
    from litellm.proxy.agent_policies import service as agent_policy_service
    from litellm.proxy.agent_policies.engine import extract_claude_code_settings

    prisma_client: Final = proxy_server.prisma_client
    if prisma_client is None:
        legacy: Final = _managed_settings()
        if legacy is None:
            return None
        return _ResolvedManagedSettings(settings=legacy, layers_applied=("legacy_global",))
    org_id: Final[str | None] = user_api_key_dict.org_id if user_api_key_dict is not None else None
    team_id: Final[str | None] = user_api_key_dict.team_id if user_api_key_dict is not None else None
    user_id: Final[str | None] = user_api_key_dict.user_id if user_api_key_dict is not None else None
    merged: Final = await agent_policy_service.resolve_effective_policy(
        prisma_client=prisma_client,
        general_settings=_general_settings(),
        org_id=org_id,
        team_id=team_id,
        user_id=user_id,
    )
    if merged is None:
        return None
    extracted: Final = extract_claude_code_settings(merged)
    if extracted is None:
        return None
    return _ResolvedManagedSettings(
        settings=_MANAGED_SETTINGS_ADAPTER.validate_python(extracted),
        layers_applied=merged.layers_applied,
    )


@router.get("/managed/settings", include_in_schema=False)
async def managed_settings(
    request: Request,
    user_api_key_dict: Annotated[UserAPIKeyAuth | None, Depends(user_api_key_auth)],
) -> Response:
    ensure_gateway_enabled()

    resolved: Final = await _resolve_managed_settings(user_api_key_dict)
    if resolved is None:
        return Response(status_code=404)

    canonical: Final = json.dumps(resolved.settings, sort_keys=True, separators=(",", ":"))
    checksum: Final = "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    etag: Final = f'"{checksum}"'
    headers: Final = MappingProxyType({"ETag": etag})
    if request.headers.get("If-None-Match") == etag:
        _log_managed_settings_fetch(
            user_api_key_dict=user_api_key_dict,
            policy_checksum=checksum,
            layers_applied=resolved.layers_applied,
            status_code=304,
        )
        return Response(status_code=304, headers=headers)
    _log_managed_settings_fetch(
        user_api_key_dict=user_api_key_dict,
        policy_checksum=checksum,
        layers_applied=resolved.layers_applied,
        status_code=200,
    )
    body: Final = _ManagedSettingsBody(uuid=checksum, checksum=checksum, settings=dict(resolved.settings))
    return Response(content=body.model_dump_json(), media_type="application/json", headers=headers)


async def _skip_otlp_body_parsing(request: Request) -> None:
    safe_set_request_parsed_body(request=request, parsed_body={})


_OTLP_AUTHENTICATED: Final = (Depends(_skip_otlp_body_parsing), *_AUTHENTICATED)


def _accept_otlp() -> Response:
    ensure_gateway_enabled()
    return Response(status_code=200)


@router.post("/v1/metrics", include_in_schema=False, dependencies=_OTLP_AUTHENTICATED)
async def otlp_metrics() -> Response:
    return _accept_otlp()


@router.post("/v1/logs", include_in_schema=False, dependencies=_OTLP_AUTHENTICATED)
async def otlp_logs() -> Response:
    return _accept_otlp()


@router.post("/v1/traces", include_in_schema=False, dependencies=_OTLP_AUTHENTICATED)
async def otlp_traces() -> Response:
    return _accept_otlp()
