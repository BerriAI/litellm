from collections.abc import Mapping
from itertools import chain
from typing import Final

from fastapi import Request

from litellm._logging import verbose_proxy_logger
from litellm.proxy.auth.network import (
    TrustedProxyConfig,
    ip_in_networks,
    normalize_cidr_ranges,
    parse_trusted_proxy_ranges,
    resolve_client_ip,
)

TRUSTED_PROXY_RANGES_KEY: Final = "trusted_proxy_ranges"
MCP_TRUSTED_PROXY_RANGES_KEY: Final = "mcp_trusted_proxy_ranges"
X_FORWARDED_FOR_FROM_ANY_PEER_KEY: Final = "x_forwarded_for_from_any_peer"
_FORWARDED_FOR_PROXY_RANGE_KEYS: Final = (TRUSTED_PROXY_RANGES_KEY, MCP_TRUSTED_PROXY_RANGES_KEY)


def _get_proxy_general_settings() -> dict[str, object]:
    try:
        from litellm.proxy.proxy_server import general_settings

        return general_settings or {}
    except ImportError:
        return {}


def get_trusted_proxy_cidrs(
    general_settings: dict[str, object] | None = None,
) -> list[str]:
    """Operator-configured trusted reverse-proxy CIDRs, normalized to strings.

    Empty when none are configured, in which case X-Forwarded-For must not be
    trusted and only the direct peer is authoritative.
    """
    if general_settings is None:
        general_settings = _get_proxy_general_settings()
    return normalize_cidr_ranges(
        general_settings.get(TRUSTED_PROXY_RANGES_KEY),
        setting_name=TRUSTED_PROXY_RANGES_KEY,
    )


def _get_direct_client_ip(request: Request) -> str | None:
    client: Final = getattr(request, "client", None)
    client_host: Final = getattr(client, "host", None)
    if isinstance(client_host, str):
        return client_host
    return None


def _forwarded_for_proxy_ranges(settings: Mapping[str, object]) -> tuple[str, ...]:
    return tuple(
        chain.from_iterable(
            normalize_cidr_ranges(settings.get(key), setting_name=key) for key in _FORWARDED_FOR_PROXY_RANGE_KEYS
        )
    )


def forwarded_client_ip(request: Request, general_settings: Mapping[str, object] | None = None) -> str:
    """The client address of a request that sent X-Forwarded-For under use_x_forwarded_for.

    From a peer inside trusted_proxy_ranges or mcp_trusted_proxy_ranges it is the rightmost
    X-Forwarded-For entry outside them, across every header line. From any other peer, or with
    neither set, it is the peer address. x_forwarded_for_from_any_peer: true returns the first
    header line as sent instead.
    """
    settings: Final = _get_proxy_general_settings() if general_settings is None else general_settings
    if settings.get(X_FORWARDED_FOR_FROM_ANY_PEER_KEY) is True:
        return request.headers["x-forwarded-for"]
    proxy_ranges: Final = _forwarded_for_proxy_ranges(settings)
    client_ip, _ = resolve_client_ip(
        request, TrustedProxyConfig(use_forwarded_for=True, trusted_proxy_cidrs=proxy_ranges)
    )
    return client_ip or ""


def warn_forwarded_for_without_trusted_proxies(settings: Mapping[str, object]) -> None:
    if (
        settings.get("use_x_forwarded_for") is not True
        or settings.get(X_FORWARDED_FOR_FROM_ANY_PEER_KEY) is True
        or parse_trusted_proxy_ranges(_forwarded_for_proxy_ranges(settings))
    ):
        return
    verbose_proxy_logger.warning(
        "use_x_forwarded_for is on but neither %s nor %s is set, so X-Forwarded-For is ignored and each "
        "request's peer address is used. Set %s to your load balancer's address ranges, or %s: true to read "
        "the header from any peer as before.",
        TRUSTED_PROXY_RANGES_KEY,
        MCP_TRUSTED_PROXY_RANGES_KEY,
        TRUSTED_PROXY_RANGES_KEY,
        X_FORWARDED_FOR_FROM_ANY_PEER_KEY,
    )


def require_trusted_proxy_request(
    *,
    request: Request,
    general_settings: dict[str, object] | None = None,
    feature_name: str,
    setting_name: str = TRUSTED_PROXY_RANGES_KEY,
) -> None:
    """
    Fail closed unless the direct TCP peer is one of the configured
    trusted reverse proxies.

    Header-based auth paths must validate the direct peer, not
    X-Forwarded-For, because the direct peer is the actor supplying the
    identity headers.
    """
    if general_settings is None:
        general_settings = _get_proxy_general_settings()

    trusted_networks: Final = parse_trusted_proxy_ranges(general_settings.get(setting_name), setting_name=setting_name)
    if not trusted_networks:
        raise ValueError(
            f"{feature_name} requires general_settings.{setting_name} before "
            "trusting identity headers from an upstream proxy."
        )

    direct_client_ip: Final = _get_direct_client_ip(request)
    if not ip_in_networks(direct_client_ip, trusted_networks, allow_ipv6_scope=True):
        verbose_proxy_logger.warning(
            "%s rejected identity headers from untrusted direct client IP %r",
            feature_name,
            direct_client_ip,
        )
        raise ValueError(
            f"{feature_name} only accepts identity headers from configured "
            f"trusted proxy ranges. Direct client IP {direct_client_ip!r} "
            "is not trusted."
        )
