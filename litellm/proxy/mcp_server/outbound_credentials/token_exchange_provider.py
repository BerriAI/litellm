"""Composition root for the v2-native token_exchange (OBO) exchanger.

Wires the pure ``OboTokenExchanger`` to its runtime edges: the real httpx POST against the IdP and
the configured cache sizing/TTL constants. ``build_token_exchanger`` is built once at egress
construction and reused, so the in-process exchanged-token cache survives across requests. Unlike the
per-user store, nothing here reads a runtime global at build time (the httpx client is acquired per
call), so it needs no lazy wrapper.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

import httpx2 as httpx
from pydantic import TypeAdapter

from litellm._logging import verbose_logger
from litellm.constants import (
    MCP_OAUTH2_TOKEN_CACHE_DEFAULT_TTL,
    MCP_OAUTH2_TOKEN_CACHE_MIN_TTL,
    MCP_OAUTH2_TOKEN_EXPIRY_BUFFER_SECONDS,
    MCP_TOKEN_EXCHANGE_CACHE_MAX_SIZE,
)
from litellm.litellm_core_utils.url_utils import OutboundDNSResolutionError, SSRFError
from litellm.proxy.mcp_server.outbound_credentials.oauth_token_store import (
    InMemoryTokenCacheBackend,
)
from litellm.proxy.mcp_server.outbound_credentials.token_exchanger import (
    OboTokenExchanger,
    SubjectTokenRejected,
    TokenExchangeClientError,
    TokenExchangeEndpointRefused,
)
from litellm.proxy.mcp_server.outbound_credentials.types import (
    OAuthEndpointTrust,
)

# RFC 6749 5.2 error codes that mean the gateway's own request/credentials are wrong (not the
# caller's subject token), so they surface as a 500 the caller can't fix by re-authenticating.
_GATEWAY_FAULT_OAUTH_ERRORS: Final = frozenset(
    {"invalid_client", "unauthorized_client", "unsupported_grant_type", "invalid_target", "invalid_scope"}
)
_DECODED_JSON: Final = TypeAdapter(object)


def _oauth_error_fields(response: httpx.Response) -> tuple[str | None, str | None]:
    """Read the RFC 6749 5.2 ``error`` code and the IdP's step-up ``claims`` blob from a
    token-endpoint error body, as ``(error, claims)`` with None for whatever is absent.

    ``claims`` is the Entra Conditional Access / CAE challenge (a JSON string the client must
    replay to the IdP to satisfy the step-up); it is the caller's own requirement, not an IdP
    internal, so it may travel to the caller. The ``error_description`` is deliberately not read:
    it can carry IdP internals and must never reach the caller.
    """
    try:
        body: Final = _DECODED_JSON.validate_python(response.json())
    except Exception:  # noqa: BLE001
        return None, None
    if not isinstance(body, dict):
        return None, None
    code: Final = body.get("error")
    claims: Final = body.get("claims")
    return (
        code if isinstance(code, str) else None,
        claims if isinstance(claims, str) and claims else None,
    )


async def _post_exchange_endpoint(
    url: str,
    form: Mapping[str, str],
    client_auth_headers: Mapping[str, str],
    *,
    endpoint_trust: OAuthEndpointTrust | None = None,
) -> dict[str, object] | None:
    from litellm.llms.custom_httpx.http_handler import (  # noqa: PLC0415
        get_async_httpx_client,  # pyright: ignore
    )
    from litellm.proxy.mcp_server.oauth_utils import (  # noqa: PLC0415  # avoid a cycle with the credential store
        post_mcp_oauth_endpoint,
        should_follow_mcp_oauth_redirects,
        validate_trusted_oauth_endpoint,
    )
    from litellm.types.llms.custom_http import httpxSpecialProvider  # noqa: PLC0415

    # litellm's httpx handler and httpx.Response are only partially typed; the IdP returns a JSON
    # object and the exchanger validates each field, so the untyped boundary is contained here.
    # A 4xx is the IdP rejecting the subject (non-retryable -> 401 via SubjectTokenRejected); any
    # other failure is a miss (-> None -> upstream_unavailable -> 503), matching v1's fail-closed.
    headers: Final = {"Accept": "application/json", **client_auth_headers}
    trust: Final = endpoint_trust or OAuthEndpointTrust()
    try:
        pinned_ips: Final = await validate_trusted_oauth_endpoint(
            url,
            configured_urls=trust.configured_urls,
        )
        client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.MCP)  # pyright: ignore
        response: Final = await post_mcp_oauth_endpoint(
            client,
            url,
            pinned_ips=pinned_ips,
            headers=headers,
            data=form,
            follow_redirects=should_follow_mcp_oauth_redirects(),
        )
        response.raise_for_status()  # pyright: ignore
        parsed: Final[object] = response.json()  # pyright: ignore
    except httpx.HTTPStatusError as status_err:
        status_code: Final = status_err.response.status_code
        if 400 <= status_code < 500:
            oauth_error, claims = _oauth_error_fields(status_err.response)
            if oauth_error in _GATEWAY_FAULT_OAUTH_ERRORS:
                verbose_logger.warning(
                    "MCP token exchange rejected as %s (HTTP %d); check the gateway client credentials, "
                    "audience, and scope for this server",
                    oauth_error,
                    status_code,
                )
                raise TokenExchangeClientError(oauth_error) from status_err
            raise SubjectTokenRejected(
                f"IdP rejected the subject token (HTTP {status_code})",
                claims=claims,
            ) from status_err
        verbose_logger.warning("MCP token exchange request failed: %s", status_err)
        return None
    except Exception as exc:  # noqa: BLE001
        verbose_logger.warning("MCP token exchange request failed: %s", exc)
        if isinstance(exc, SSRFError) and not isinstance(exc, OutboundDNSResolutionError):
            raise TokenExchangeEndpointRefused from exc
        return None
    if not isinstance(parsed, dict):
        # A valid-but-non-object JSON body (list/string/number) would crash the field parsing; map it
        # to a miss so it surfaces as a typed upstream_unavailable, not a 500.
        verbose_logger.warning("MCP token exchange returned non-object JSON (%s)", type(parsed).__name__)
        return None
    return parsed  # pyright: ignore


def build_token_exchanger() -> OboTokenExchanger:
    async def _trusted_post(
        url: str,
        form: Mapping[str, str],
        client_auth_headers: Mapping[str, str],
        endpoint_trust: OAuthEndpointTrust,
    ) -> Mapping[str, object] | None:
        return await _post_exchange_endpoint(url, form, client_auth_headers, endpoint_trust=endpoint_trust)

    return OboTokenExchanger(
        _post_exchange_endpoint,
        trusted_http_post=_trusted_post,
        cache=InMemoryTokenCacheBackend(max_size=MCP_TOKEN_EXCHANGE_CACHE_MAX_SIZE),
        default_ttl_seconds=MCP_OAUTH2_TOKEN_CACHE_DEFAULT_TTL,
        min_ttl_seconds=MCP_OAUTH2_TOKEN_CACHE_MIN_TTL,
        expiry_buffer_seconds=MCP_OAUTH2_TOKEN_EXPIRY_BUFFER_SECONDS,
    )
