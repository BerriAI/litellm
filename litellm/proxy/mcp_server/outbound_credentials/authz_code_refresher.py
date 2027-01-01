"""v2-native refresher for the ``authorization_code`` mode: the refresh_token grant, then persist.

Mints a fresh access token from a stored refresh_token by POSTing the RFC 6749 refresh_token grant to
the server's token endpoint, persists the rotated triple, and returns the new typed ``OAuthToken`` for
``RefreshingTokenStore`` to cache. The HTTP post and the persist are injected, so the orchestration
and the (untyped) response parsing stay testable without a live IdP or DB. Replaces v1's
``refresh_user_oauth_token`` as part of step 1b; rotation safety - one refresh per (user, server)
across replicas - is the wrapping store's distributed single-flight, not this refresher's concern.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypeAlias

from fastapi import HTTPException

from litellm._logging import verbose_logger
from litellm.proxy.mcp_server.auth.token_endpoint_auth import (
    TokenEndpointAuthConfigError,
)
from litellm.proxy.mcp_server.oauth_identity_binding import (
    BindingValidator,
    RefreshTokenPresented,
    enforce_oauth_identity_binding,
)
from litellm.proxy.mcp_server.oauth_utils import build_upstream_oauth2_token_request, get_cimd_client_id
from litellm.proxy.mcp_server.outbound_credentials.oauth_token_store import (
    OAuthToken,
)
from litellm.proxy.mcp_server.outbound_credentials.result import Error, Ok, Result
from litellm.proxy.mcp_server.outbound_credentials.types import CredError

if TYPE_CHECKING:
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

ServerLookup = Callable[[str], "MCPServer | None"]


@dataclass(frozen=True, slots=True)
class AuthorizationCodeTokenSuccess:
    body: dict[str, object] | None = None
    tag: Literal["success"] = "success"


@dataclass(frozen=True, slots=True)
class AuthorizationCodeTokenDenied:
    status_code: int
    body: dict[str, object]
    detail: str
    tag: Literal["denied"] = "denied"


@dataclass(frozen=True, slots=True)
class AuthorizationCodeTokenUnreachable:
    detail: str
    tag: Literal["unreachable"] = "unreachable"


AuthorizationCodeTokenOutcome: TypeAlias = (
    AuthorizationCodeTokenSuccess | AuthorizationCodeTokenDenied | AuthorizationCodeTokenUnreachable
)
TokenEndpointPost: TypeAlias = Callable[[str, dict[str, str], dict[str, str]], Awaitable[AuthorizationCodeTokenOutcome]]
ServerTokenEndpointPost: TypeAlias = Callable[
    ["MCPServer", str, dict[str, str], dict[str, str]], Awaitable[AuthorizationCodeTokenOutcome]
]


class CredentialPersist(Protocol):
    async def __call__(
        self,
        user_id: str,
        server_id: str,
        access_token: str,
        refresh_token: str | None,
        expires_in: int | None,
        scopes: tuple[str, ...] | None,
        identity_binding_proof: str | None = None,
        cimd_client_id: str | None = None,
        refreshed_from: str | None = None,
    ) -> bool | None: ...


CredentialRevoker: TypeAlias = Callable[[str, str, str, str | None], Awaitable[None]]
RefusalRecorder: TypeAlias = Callable[[str, str, str, str, float], Awaitable[None]]

# "dead" ends the login, "unclear" ends it only once the provider has refused for the grace period, "kept" never does.
RefusalVerdict: TypeAlias = Literal["dead", "unclear", "kept"]

_DEAD_GRANT_ERRORS: Final = frozenset(
    {"invalid_grant", "bad_refresh_token", "invalid_refresh_token", "token_expired", "token_revoked"}
)
UNCLEAR_REFUSAL_GRACE_SECONDS: Final = 300.0
# The only provider error codes that are logged by name. Any other text could repeat a credential.
_LOGGED_ERRORS: Final = _DEAD_GRANT_ERRORS | {
    "access_denied",
    "bad_client_secret",
    "incorrect_client_credentials",
    "invalid_client",
    "invalid_client_id",
    "invalid_request",
    "invalid_scope",
    "invalid_target",
    "invalid_token",
    "server_error",
    "temporarily_unavailable",
    "unauthorized_client",
    "unsupported_grant_type",
}


def _parse_expires_in(raw: object) -> int | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        try:
            return int(raw)
        except ValueError:
            return None
    return None


def _parse_scopes(raw: object) -> tuple[str, ...] | None:
    return tuple(raw.split()) if isinstance(raw, str) else None


class AuthorizationCodeRefresher:
    """``TokenRefresher`` for authorization_code: refresh_token grant against the server, then persist.

    ``token_endpoint`` POSTs the OAuth form and returns the parsed JSON body (``None`` on any
    transport/HTTP failure, mirroring v1: a failed refresh is a miss, not a 500). ``persist`` writes
    the rotated triple for ``(user, server)`` - the v1 ``store_user_oauth_credential`` write, which
    stays. Returns ``None`` (the arm challenges) when there is no refresh_token, the server lacks a
    token endpoint, or the grant fails; never a stale or partial token. A rotated refresh_token from
    the response replaces the old one; an omitted one is carried forward, as are the recorded scopes
    when the response omits ``scope``.
    """

    def __init__(
        self,
        server_lookup: ServerLookup,
        token_endpoint: TokenEndpointPost,
        persist: CredentialPersist,
        *,
        revoke: CredentialRevoker | None = None,
        record_refusal: RefusalRecorder | None = None,
        clock: Callable[[], float] = time.time,
        identity_validator: BindingValidator = enforce_oauth_identity_binding,
        post_for_server: ServerTokenEndpointPost | None = None,
    ) -> None:
        self._server_lookup = server_lookup
        self._token_endpoint = token_endpoint
        self._persist = persist
        self._revoke = revoke
        self._record_refusal = record_refusal
        self._clock = clock
        self._identity_validator = identity_validator
        self._post_for_server = post_for_server

    async def refresh(self, user_id: str, server_id: str, token: OAuthToken) -> Result[OAuthToken, CredError]:
        try:
            return await self._refresh(user_id, server_id, token)
        except HTTPException as exc:
            if exc.status_code != 403:
                raise
            return Error(CredError.of_precondition_required("OAuth identity binding verification failed."))

    async def _refresh(self, user_id: str, server_id: str, token: OAuthToken) -> Result[OAuthToken, CredError]:
        if token.refresh_token is None:
            await self._revoke_dead_grant(user_id, server_id, token)
            return Error(CredError.of_unauthorized("Authorization required: complete the OAuth flow for this server."))
        server: Final = self._server_lookup(server_id)
        if server is None:
            return Error(CredError.of_misconfigured("OAuth server configuration is missing"))
        token_url: Final = server.effective_token_url
        if not token_url:
            return Error(CredError.of_misconfigured("OAuth server configuration is missing a token endpoint"))

        cimd_client_id: Final = token.cimd_client_id or get_cimd_client_id(server)
        try:
            token_request: Final = build_upstream_oauth2_token_request(
                server,
                auth_method=server.token_endpoint_auth_method,
                client_id=server.client_id,
                client_secret=server.client_secret,
                cimd_client_id=cimd_client_id,
            )
        except TokenEndpointAuthConfigError as exc:
            verbose_logger.warning("MCP OAuth refresh misconfigured for server %s: %s", server_id, exc)
            return Error(CredError.of_misconfigured("OAuth token endpoint client authentication is misconfigured"))
        binding: Final = server.oauth_identity_binding
        if binding is not None and binding.mode == "enforce":
            await self._identity_validator(
                server=server,
                token_response={},
                litellm_user_id=user_id,
                grant_type="refresh_token",
                refresh_ownership=RefreshTokenPresented(token.refresh_token),
            )
        form: Final = {
            "grant_type": "refresh_token",
            "refresh_token": token.refresh_token,
            **token_request.body,
        }
        outcome: Final = (
            await self._post_for_server(server, token_url, form, token_request.headers)
            if self._post_for_server is not None
            else await self._token_endpoint(token_url, form, token_request.headers)
        )
        match outcome:
            case AuthorizationCodeTokenUnreachable():
                return Error(
                    CredError.of_upstream_unavailable("OAuth token endpoint is unreachable; retry the request.")
                )
            case AuthorizationCodeTokenDenied():
                return Error(await self._handle_refusal(user_id, server_id, token, outcome))
            case AuthorizationCodeTokenSuccess():
                body: Final = outcome.body or {}
        access_token: Final = body.get("access_token")
        if not isinstance(access_token, str) or not access_token:
            if body.get("error") or body.get("ok") is False:
                refusal: Final = AuthorizationCodeTokenDenied(
                    status_code=200, body=body, detail="token endpoint returned HTTP 200 with error"
                )
                return Error(await self._handle_refusal(user_id, server_id, token, refusal))
            return Error(CredError.of_upstream_unavailable("OAuth token endpoint response is missing an access token."))

        binding_proof: Final = await self._identity_validator(
            server=server,
            token_response=body,
            litellm_user_id=user_id,
            grant_type="refresh_token",
            refresh_ownership=RefreshTokenPresented(token.refresh_token),
        )
        rotated: Final = body.get("refresh_token")
        new_refresh: Final = rotated if isinstance(rotated, str) and rotated else token.refresh_token
        expires_in: Final = _parse_expires_in(body.get("expires_in"))
        granted_scopes: Final = _parse_scopes(body.get("scope"))
        scopes: Final = granted_scopes if granted_scopes is not None else token.scopes

        stored: Final = await self._persist(
            user_id,
            server_id,
            access_token,
            new_refresh,
            expires_in,
            scopes,
            **({"identity_binding_proof": binding_proof} if binding_proof is not None else {}),
            **({"cimd_client_id": cimd_client_id} if cimd_client_id is not None else {}),
            refreshed_from=token.refresh_token,
        )
        if stored is not True:
            return Error(
                CredError.of_upstream_unavailable("OAuth token refresh could not be persisted; retry the request.")
            )
        return Ok(
            OAuthToken(
                access_token=access_token,
                expires_at=self._clock() + expires_in if expires_in is not None else None,
                refresh_token=new_refresh,
                scopes=scopes,
                identity_binding_proof=binding_proof,
                cimd_client_id=cimd_client_id,
            )
        )

    async def _revoke_dead_grant(self, user_id: str, server_id: str, token: OAuthToken) -> None:
        if self._revoke is not None:
            await self._revoke(user_id, server_id, token.access_token, token.refresh_token)

    async def _handle_refusal(
        self,
        user_id: str,
        server_id: str,
        token: OAuthToken,
        refusal: AuthorizationCodeTokenDenied,
    ) -> CredError:
        failure, verdict = self._classify_error_body(refusal.status_code, refusal.body, refusal.detail)
        refused_since: Final = token.refresh_refused_since
        now: Final = self._clock()
        ends_login: Final = verdict == "dead" or (
            verdict == "unclear" and refused_since is not None and now - refused_since >= UNCLEAR_REFUSAL_GRACE_SECONDS
        )

        error: Final = refusal.body.get("error")
        listed_error: Final = error if isinstance(error, str) and error in _LOGGED_ERRORS else "unlisted"
        verbose_logger.warning(
            "MCP OAuth refresh refused for server %s: HTTP %s, error=%s; %s login",
            server_id,
            refusal.status_code,
            "none" if error is None else listed_error,
            "ending" if ends_login else "keeping",
        )
        if ends_login:
            await self._revoke_dead_grant(user_id, server_id, token)
            return CredError.of_unauthorized("The upstream OAuth grant is no longer valid; sign in again.")
        is_first_unclear: Final = verdict == "unclear" and refused_since is None
        if is_first_unclear and token.refresh_token and self._record_refusal is not None:
            await self._record_refusal(user_id, server_id, token.access_token, token.refresh_token, now)
        return failure

    def _classify_error_body(
        self, status_code: int, body: Mapping[str, object], detail: str
    ) -> tuple[CredError, RefusalVerdict]:
        error: Final = body.get("error")
        error_code: Final = error if isinstance(error, str) else None
        is_unparsed_success: Final = status_code < 300 and not body
        is_transient_status: Final = is_unparsed_success or status_code >= 500 or status_code == 429
        if is_transient_status or error_code in {"server_error", "temporarily_unavailable"}:
            return (
                CredError.of_upstream_unavailable(
                    "OAuth token endpoint is temporarily unavailable; retry the request."
                ),
                "kept",
            )
        if error_code in {
            "invalid_client",
            "unsupported_grant_type",
            "invalid_target",
            "incorrect_client_credentials",
            "invalid_client_id",
            "bad_client_secret",
        }:
            return (
                CredError.of_misconfigured(f"OAuth token endpoint rejected the refresh grant: {detail}"),
                "kept",
            )
        if error_code == "unauthorized_client":
            return (
                CredError.of_unauthorized("The upstream OAuth grant is no longer valid; sign in again."),
                "kept",
            )
        is_http_200_error: Final = status_code == 200 and (bool(error) or body.get("ok") is False)
        is_explicit_401_error: Final = status_code == 401 and bool(error)
        is_forbidden_invalid_grant: Final = status_code == 403 and error_code == "invalid_grant"
        if any((status_code == 400, is_explicit_401_error, is_http_200_error, is_forbidden_invalid_grant)):
            if error_code in _DEAD_GRANT_ERRORS:
                return (
                    CredError.of_unauthorized("The upstream OAuth grant is no longer valid; sign in again."),
                    "dead",
                )
            return (
                CredError.of_upstream_unavailable(
                    "OAuth token endpoint refused the refresh without a known reason; retry the request."
                ),
                "unclear",
            )
        return (
            CredError.of_misconfigured(f"OAuth token endpoint rejected the refresh grant: {detail}"),
            "kept",
        )
