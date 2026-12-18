"""The ``client_credentials`` (M2M) arm's token source and retrying bearer auth.

Implements the client-credentials behavior contract for the v2 resolver:

- **Acquisition**: POST ``grant_type=client_credentials`` to the configured token endpoint with
  the configured scopes and (when set) the IdP's ``audience`` parameter, authenticating the
  client per ``token_endpoint_auth_method`` (RFC 6749 section 2.3.1, shared helper).
- **Caching**: tokens are cached per ``(client identity, server)`` where the identity key hashes
  ``token_url`` / ``client_id`` / ``client_secret`` / auth method / scopes / audience — rotating
  or re-scoping the credentials changes the key, so a stale token can never be served for the
  new identity (the contract's rotation-invalidation clause).
- **Expiry**: the cache TTL respects ``expires_in`` minus a skew so an entry lapses before the
  real token does; a response with no ``expires_in`` is cached briefly
  (``default_ttl_seconds``), not assumed long-lived. No refresh_token is ever expected.
- **401 recovery**: ``ClientCredentialsBearerAuth`` retries an upstream request exactly once
  after a 401 — discard the cached token, mint a fresh one, resend; a second failure surfaces
  the upstream's own auth error unchanged.
- **No user context**: nothing here reads a ``Subject``; every caller shares the one client
  identity.

The token-endpoint POST is injected (``M2MTokenEndpointPost``) so the grant orchestration is
testable without a live IdP; ``post_client_credentials_grant`` is the httpx edge. Failures are
values: the source returns ``Result[OAuthToken, CredError]``; only the httpx edge touches
exceptions.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator
from dataclasses import dataclass, field
from typing import Annotated, Final, Literal

import httpx
import httpx2
from pydantic import ConfigDict, Field, SecretStr, TypeAdapter, ValidationError
from typing_extensions import assert_never

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.url_utils import OutboundDNSResolutionError, SSRFError
from litellm.proxy._experimental.mcp_server.outbound_credentials.oauth_token_store import (
    InMemoryTokenCacheBackend,
    OAuthToken,
    TokenCacheBackend,
)
from litellm.proxy._experimental.mcp_server.outbound_credentials.result import (
    Error,
    Ok,
    Result,
)
from litellm.proxy._experimental.mcp_server.outbound_credentials.types import (
    ClientCredentialsConfig,
    CredError,
    HeaderCarrier,
    OAuthEndpointTrust,
)
from litellm.types.llms.base import LiteLLMBaseModel


class TokenEndpointSuccess(LiteLLMBaseModel):
    """The endpoint returned a JSON object; field validation is the caller's job."""

    model_config = ConfigDict(frozen=True)
    tag: Literal["success"] = "success"
    body: dict[str, object]


class TokenEndpointDenied(LiteLLMBaseModel):
    """The endpoint answered but did not grant a token (an HTTP error or a non-JSON body)."""

    model_config = ConfigDict(frozen=True)
    tag: Literal["denied"] = "denied"
    status_code: int
    detail: str


class TokenEndpointUnreachable(LiteLLMBaseModel):
    """The endpoint could not be reached (DNS, TLS, connect/read failure)."""

    model_config = ConfigDict(frozen=True)
    tag: Literal["unreachable"] = "unreachable"
    detail: str


class TokenEndpointRefused(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    tag: Literal["refused"] = "refused"


TokenEndpointOutcome = Annotated[
    TokenEndpointSuccess | TokenEndpointDenied | TokenEndpointUnreachable | TokenEndpointRefused,
    Field(discriminator="tag"),
]

M2MTokenEndpointPost = Callable[[str, "dict[str, str]", "dict[str, str]"], Awaitable[TokenEndpointOutcome]]


_TOKEN_BODY_ADAPTER: Final[TypeAdapter[dict[str, object]]] = TypeAdapter(dict[str, object])


async def post_client_credentials_grant(
    url: str,
    form: dict[str, str],
    headers: dict[str, str],
    *,
    endpoint_trust: OAuthEndpointTrust | None = None,
) -> TokenEndpointOutcome:
    """POST the grant to the token endpoint and classify the transport outcome.

    The httpx edge: litellm's handler raises ``HTTPStatusError`` itself on a 4xx/5xx, and every
    field the caller reads comes out of a validated ``TokenEndpointOutcome``.
    """
    from litellm.llms.custom_httpx.http_handler import (  # noqa: PLC0415  # defer heavy handler import to call time
        get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # handler factory params are coarsely typed
    )
    from litellm.proxy._experimental.mcp_server.mcp_debug import (  # noqa: PLC0415  # diagnostics import credential enums through this package
        describe_upstream_http_failure,
        describe_upstream_response,
        safe_upstream_url,
    )
    from litellm.proxy._experimental.mcp_server.oauth_utils import (  # noqa: PLC0415  # defer v1 helper import to call time
        post_mcp_oauth_endpoint,
        should_follow_mcp_oauth_redirects,
        validate_trusted_oauth_endpoint,
    )
    from litellm.types.llms.custom_http import httpxSpecialProvider  # noqa: PLC0415  # deferred with the handler import

    trust: Final = endpoint_trust or OAuthEndpointTrust()
    try:
        pinned_ips: Final = await validate_trusted_oauth_endpoint(
            url,
            configured_urls=trust.configured_urls,
        )
        client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.Oauth2Check)
        response: Final = await post_mcp_oauth_endpoint(
            client,
            url,
            pinned_ips=pinned_ips,
            headers={"Accept": "application/json", **headers},
            data=form,
            follow_redirects=should_follow_mcp_oauth_redirects(),
        )
    except httpx.HTTPStatusError as status_err:
        status_code: Final = status_err.response.status_code
        verbose_logger.warning(
            "OAuth2 client_credentials token request denied:\n  upstream exchange: %s",
            describe_upstream_http_failure(status_err),
        )
        return TokenEndpointDenied(status_code=status_code, detail=f"token endpoint returned HTTP {status_code}")
    except OutboundDNSResolutionError:
        verbose_logger.warning("OAuth2 client_credentials could not resolve %s", safe_upstream_url(httpx.URL(url)))
        return TokenEndpointUnreachable(detail="DNS resolution failed")
    except SSRFError as exc:
        verbose_logger.warning("OAuth2 client_credentials token endpoint refused: %s", exc)
        return TokenEndpointRefused()
    except Exception as exc:  # noqa: BLE001  # any transport failure is the same outcome: unreachable
        verbose_logger.warning(
            "OAuth2 client_credentials POST %s failed: %s", safe_upstream_url(httpx.URL(url)), type(exc).__name__
        )
        return TokenEndpointUnreachable(detail=type(exc).__name__)
    try:
        body: Final = _TOKEN_BODY_ADAPTER.validate_json(response.content)
    except ValidationError:
        verbose_logger.warning("OAuth2 client_credentials invalid response: %s", describe_upstream_response(response))
        return TokenEndpointDenied(
            status_code=response.status_code, detail="token endpoint returned a non-JSON-object body"
        )
    access_token: Final = body.get("access_token")
    if not isinstance(access_token, str) or not access_token:
        verbose_logger.warning(
            "OAuth2 client_credentials response has no access token | %s", describe_upstream_response(response)
        )
    return TokenEndpointSuccess(body=body)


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


def _parse_granted_scopes(raw: object) -> tuple[str, ...] | None:
    return tuple(raw.split()) if isinstance(raw, str) and raw else None


@dataclass(frozen=True, slots=True)
class _PreparedGrant:
    """A validated, ready-to-POST grant plus the identity key its token caches under."""

    token_url: str
    form: dict[str, str]
    headers: dict[str, str]
    identity_key: str
    endpoint_trust: OAuthEndpointTrust = field(default_factory=OAuthEndpointTrust)


class ClientCredentialsTokenSource:
    """Cached M2M access tokens, one per ``(client identity, server)``.

    ``get`` serves from the cache while the entry's TTL (derived from ``expires_in`` minus
    ``expiry_skew_seconds``) holds, fetching under a per-server lock so concurrent misses
    produce one grant. ``refetch`` is the 401-recovery path: it drops the failed token and
    mints a fresh one, unless a concurrent caller already replaced it.
    """

    def __init__(
        self,
        post: M2MTokenEndpointPost = post_client_credentials_grant,
        *,
        backend: TokenCacheBackend | None = None,
        default_ttl_seconds: float = 300.0,
        expiry_skew_seconds: float = 60.0,
        min_cache_seconds: float = 10.0,
        max_locks: int = 1024,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._post = post
        self._backend: TokenCacheBackend = backend or InMemoryTokenCacheBackend(clock=clock)
        self._default_ttl_seconds = default_ttl_seconds
        self._expiry_skew_seconds = expiry_skew_seconds
        self._min_cache_seconds = min_cache_seconds
        self._max_locks = max_locks
        self._clock = clock
        self._locks: dict[str, asyncio.Lock] = {}

    def _lock(self, server_id: str) -> asyncio.Lock:
        """Per-server single-flight lock, bounded so ephemeral server ids (e.g. the REST tools
        preview mints a fresh id per call) cannot grow the dict for the life of the process.
        Evicting the oldest entry while a task still holds it only means a concurrent caller for
        that server may run its own grant — single-flight is an optimization, not correctness.
        """
        if server_id not in self._locks and len(self._locks) >= self._max_locks:
            self._locks.pop(next(iter(self._locks)), None)
        return self._locks.setdefault(server_id, asyncio.Lock())

    async def get(self, server_id: str, config: ClientCredentialsConfig) -> Result[OAuthToken, CredError]:
        match _prepare_grant(config):
            case Error(err):
                return Error(err)
            case Ok(grant):
                cached = await self._backend.get(grant.identity_key, server_id)
                if cached is not None:
                    return Ok(cached)
                async with self._lock(server_id):
                    cached = await self._backend.get(grant.identity_key, server_id)
                    if cached is not None:
                        return Ok(cached)
                    return await self._fetch_and_cache(server_id, grant)

    async def refetch(self, server_id: str, config: ClientCredentialsConfig, failed_access_token: str) -> str | None:
        """Replace a token the upstream just 401'd; returns the fresh bearer value or ``None``.

        Runs under the same per-server lock as ``get``: if a concurrent caller already replaced
        the failed token, that replacement is returned without another grant, so a burst of 401s
        yields one fetch. A failed refetch returns ``None`` and the caller surfaces the
        upstream's original auth error (the contract's retry-once-then-give-up clause).
        """
        match _prepare_grant(config):
            case Error(_):
                return None
            case Ok(grant):
                async with self._lock(server_id):
                    cached: Final = await self._backend.get(grant.identity_key, server_id)
                    if cached is not None and cached.access_token != failed_access_token:
                        return cached.access_token
                    await self._backend.delete(grant.identity_key, server_id)
                    match await self._fetch_and_cache(server_id, grant):
                        case Ok(token):
                            return token.access_token
                        case Error(_):
                            return None

    async def _fetch_and_cache(self, server_id: str, grant: _PreparedGrant) -> Result[OAuthToken, CredError]:
        outcome: Final = (
            await post_client_credentials_grant(
                grant.token_url,
                grant.form,
                grant.headers,
                endpoint_trust=grant.endpoint_trust,
            )
            if self._post is post_client_credentials_grant
            else await self._post(grant.token_url, grant.form, grant.headers)
        )
        match outcome:
            case TokenEndpointRefused():
                return Error(CredError.of_oauth_endpoint_refused("token_url"))
            case TokenEndpointUnreachable():
                return Error(CredError.of_upstream_unavailable(f"OAuth2 token endpoint unreachable: {outcome.detail}"))
            case TokenEndpointDenied():
                if outcome.status_code >= 500:
                    return Error(CredError.of_upstream_unavailable(f"OAuth2 token endpoint failed: {outcome.detail}"))
                return Error(CredError.of_misconfigured(f"OAuth2 client_credentials grant rejected: {outcome.detail}"))
            case TokenEndpointSuccess():
                return await self._cache_token(server_id, grant, outcome.body)
        assert_never(outcome)

    async def _cache_token(
        self, server_id: str, grant: _PreparedGrant, body: dict[str, object]
    ) -> Result[OAuthToken, CredError]:
        access_token: Final = body.get("access_token")
        if not isinstance(access_token, str) or not access_token:
            return Error(CredError.of_misconfigured("OAuth2 token response is missing 'access_token'"))
        expires_in: Final = _parse_expires_in(body.get("expires_in"))
        token: Final = OAuthToken(
            access_token=access_token,
            expires_at=self._clock() + expires_in if expires_in is not None else None,
            scopes=_parse_granted_scopes(body.get("scope")) or (),
        )
        # The min-cache floor is itself capped at the token's real lifetime, so a token whose
        # expires_in is below the skew is never served past its actual expiry; a non-positive
        # expires_in caches nothing (every request re-fetches, serialized by the per-server lock).
        ttl: Final = (
            max(expires_in - self._expiry_skew_seconds, min(float(expires_in), self._min_cache_seconds), 0.0)
            if expires_in is not None
            else self._default_ttl_seconds
        )
        if ttl > 0:
            await self._backend.set(grant.identity_key, server_id, token, ttl)
        return Ok(token)


def _prepare_grant(config: ClientCredentialsConfig) -> Result[_PreparedGrant, CredError]:
    if not config.client_id or not config.client_secret or not config.token_url:
        missing: Final = ", ".join(
            name
            for name, present in (
                ("client_id", bool(config.client_id)),
                ("client_secret", bool(config.client_secret)),
                ("token_url", bool(config.token_url)),
            )
            if not present
        )
        return Error(CredError.of_misconfigured(f"client_credentials config is missing: {missing}"))

    from litellm.proxy._experimental.mcp_server.auth.token_endpoint_auth import (  # noqa: PLC0415  # keep package v1-free at import time
        build_token_endpoint_client_auth,
    )

    client_auth: Final = build_token_endpoint_client_auth(
        auth_method=config.token_endpoint_auth_method,
        client_id=config.client_id,
        client_secret=config.client_secret.get_secret_value(),
    )
    form: Final = {
        "grant_type": "client_credentials",
        **client_auth.body,
        **({"scope": " ".join(config.scopes)} if config.scopes else {}),
        **({"audience": config.audience} if config.audience else {}),
        **({"resource": config.upstream_resource} if config.upstream_resource else {}),
    }
    return Ok(
        _PreparedGrant(
            token_url=config.token_url,
            form=form,
            headers=client_auth.headers,
            identity_key=_identity_key(config),
            endpoint_trust=config.endpoint_trust,
        )
    )


def _identity_key(config: ClientCredentialsConfig) -> str:
    """Hash of everything that names the client identity; any rotation yields a new key."""
    material: Final = "\n".join(
        (
            config.token_url or "",
            config.client_id or "",
            config.client_secret.get_secret_value() if config.client_secret else "",
            config.token_endpoint_auth_method or "",
            " ".join(config.scopes),
            config.audience or "",
            config.upstream_resource or "",
        )
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


class ClientCredentialsBearerAuth(httpx2.Auth):
    """Bearer auth that retries an upstream 401 exactly once with a freshly minted token.

    The initial token was already resolved (so config/IdP failures surfaced as typed errors
    before any upstream request); ``refetch`` is the source's 401-recovery callback. If the
    refetch fails, or the retried request 401s again, the upstream's response stands.
    """

    def __init__(
        self,
        access_token: str,
        refetch: Callable[[str], Awaitable[str | None]],
        carrier: HeaderCarrier,
        *,
        granted_scopes: tuple[str, ...] | None = None,
    ) -> None:
        self._carrier = carrier
        self.header_name = carrier.header_name
        self._access_token = SecretStr(access_token)
        self._refetch = refetch
        self.subscription_identity: str | None = (
            hashlib.sha256(
                json.dumps((_identity_key(carrier), sorted(set(granted_scopes)), carrier.value_prefix)).encode()
            ).hexdigest()
            if isinstance(carrier, ClientCredentialsConfig) and granted_scopes is not None
            else None
        )

    async def async_auth_flow(self, request: httpx2.Request) -> AsyncGenerator[httpx2.Request, httpx2.Response]:
        token: Final = self._access_token.get_secret_value()
        name, value = self._carrier.header(token)
        request.headers[name] = value
        response: Final = yield request
        if response.status_code != 401:
            return
        fresh: Final = await self._refetch(token)
        if fresh is None:
            return
        self._access_token = SecretStr(fresh)
        fresh_name, fresh_value = self._carrier.header(fresh)
        request.headers[fresh_name] = fresh_value
        yield request

    def sync_auth_flow(self, request: httpx2.Request) -> Generator[httpx2.Request, httpx2.Response, None]:
        raise RuntimeError("ClientCredentialsBearerAuth only supports async httpx2 clients")
