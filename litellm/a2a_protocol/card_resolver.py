"""
Custom A2A Card Resolver for LiteLLM.

Extends the A2A SDK's card resolver to support multiple well-known paths.
"""

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Protocol, runtime_checkable
from urllib.parse import urlsplit

from litellm._logging import verbose_logger
from litellm.a2a_protocol.exceptions import A2AAgentCardDiscoveryError, A2AAgentCardError
from litellm.constants import LOCALHOST_URL_PATTERNS
from litellm.litellm_core_utils.core_helpers import has_attributes

if TYPE_CHECKING:
    import httpx
    from a2a.types import AgentCard

# Runtime imports with availability check
_A2ACardResolver: type[object] | None = None
AGENT_CARD_WELL_KNOWN_PATH: str = "/.well-known/agent-card.json"
PREV_AGENT_CARD_WELL_KNOWN_PATH: str = "/.well-known/agent.json"
FOUNDRY_AGENT_CARD_PATH: Final = "/agentCard/v1.0"
AGENT_CARD_PATH_PARAM: Final = "agent_card_path"
A2A_PROTOCOL_VERSION_PARAM: Final = "a2a_protocol_version"

try:
    from a2a.client import A2ACardResolver as _A2ACardResolver
except ImportError:
    pass

if TYPE_CHECKING:

    class _SdkCardResolver:
        base_url: str
        httpx_client: httpx.AsyncClient

        def __init__(
            self,
            httpx_client: httpx.AsyncClient,
            base_url: str,
            agent_card_path: str = AGENT_CARD_WELL_KNOWN_PATH,
        ) -> None: ...

        async def get_agent_card(
            self,
            relative_card_path: str | None = None,
            http_kwargs: Mapping[str, object] | None = None,
        ) -> AgentCard: ...

else:

    class _MissingA2ACardResolver:
        def __init__(
            self,
            httpx_client: object,
            base_url: str,
            agent_card_path: str = AGENT_CARD_WELL_KNOWN_PATH,
        ) -> None:
            raise ImportError(
                "The 'a2a' package is required for A2A agent invocation. Install it with: pip install a2a-sdk"
            )

    _SdkCardResolver: Final = _A2ACardResolver if _A2ACardResolver is not None else _MissingA2ACardResolver


@runtime_checkable
class _HasStatusCode(Protocol):
    status_code: int | None


def _discovery_status_code(failures: tuple[tuple[str, Exception], ...]) -> int:
    statuses: Final = tuple(
        error.status_code
        for _, error in failures
        if isinstance(error, _HasStatusCode) and error.status_code is not None and error.status_code != 404
    )
    return statuses[0] if statuses else 404


def _agent_origin(base_url: str) -> str | None:
    """``scheme://host`` of an agent URL that has a path, where A2A 1.0 places the well-known card; None at the root."""
    parts: Final = urlsplit(base_url)
    if not parts.path.strip("/"):
        return None
    return f"{parts.scheme}://{parts.netloc}"


def is_localhost_or_internal_url(url: str | None) -> bool:
    """
    Check if a URL is a localhost or internal URL.

    This detects common development URLs that are accidentally left in
    agent cards when deploying to production.

    Args:
        url: The URL to check

    Returns:
        True if the URL is localhost/internal
    """
    if not url:
        return False

    url_lower: Final = url.lower()

    return any(pattern in url_lower for pattern in LOCALHOST_URL_PATTERNS)


_CANONICAL_PROTOCOL_BINDINGS: Final = MappingProxyType(
    {
        "jsonrpc": "JSONRPC",
        "http+json": "HTTP+JSON",
        "grpc": "GRPC",
    }
)

_LEGACY_PROTOCOL_VERSION: Final = "0.3"
_A2A_PROTOCOL_VERSION_ALIASES: Final = MappingProxyType(
    {
        "0.3": "0.3",
        "0.3.0": "0.3",
        "1.0": "1.0",
        "1.0.0": "1.0",
    }
)


def resolve_a2a_protocol_version(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        verbose_logger.warning("Ignoring invalid %s value: %r", A2A_PROTOCOL_VERSION_PARAM, value)
        return None
    if not isinstance(value, (str, int, float)):
        verbose_logger.warning("Ignoring invalid %s value: %r", A2A_PROTOCOL_VERSION_PARAM, value)
        return None

    protocol_version: Final = _A2A_PROTOCOL_VERSION_ALIASES.get(str(value).strip())
    if protocol_version is None:
        verbose_logger.warning("Ignoring invalid %s value: %r", A2A_PROTOCOL_VERSION_PARAM, value)
    return protocol_version


def normalize_agent_card_interfaces(agent_card: "AgentCard", protocol_version: str | None = None) -> "AgentCard":
    """
    Canonicalize the supported interfaces of spec-adjacent agent cards.

    Some A2A servers (e.g. LangGraph Platform) serve agent cards with lowercase
    bindings like "jsonrpc", but a2a-sdk's ClientFactory matches bindings
    case-sensitively against its uppercase TransportProtocol constants and fails
    with "no compatible transports found." for spec-adjacent casings. The casing
    fingerprint stopped working with langgraph-api 0.15, so operators can pin
    the version per agent via ``litellm_params.a2a_protocol_version``. An explicit
    "1.0" opts out of the mis-cased downgrade.
    """
    normalized: Final = type(agent_card)()
    normalized.CopyFrom(agent_card)
    for interface in normalized.supported_interfaces:
        canonical: str | None = _CANONICAL_PROTOCOL_BINDINGS.get(interface.protocol_binding.lower())
        if canonical is None or canonical == interface.protocol_binding:
            continue
        interface.protocol_binding = canonical
        interface.protocol_version = _LEGACY_PROTOCOL_VERSION
    if protocol_version is not None:
        for interface in normalized.supported_interfaces:
            if interface.protocol_binding in _CANONICAL_PROTOCOL_BINDINGS.values():
                interface.protocol_version = protocol_version
    return normalized


class _UrlCarrier(Protocol):
    url: str


class _InterfacesCarrier(Protocol):
    @property
    def supported_interfaces(self) -> Sequence[_UrlCarrier]: ...


def _url_of(value: object) -> str | None:
    return value.url if has_attributes(value, _UrlCarrier, "url") else None


def _supported_interfaces(agent_card: object) -> Sequence[_UrlCarrier] | None:
    if has_attributes(agent_card, _InterfacesCarrier, "supported_interfaces"):
        return agent_card.supported_interfaces
    return None


def get_agent_card_url(agent_card: "AgentCard") -> str | None:
    """Return the agent endpoint URL from the resolved SDK card."""
    url: Final = _url_of(agent_card)
    if url:
        return url

    interfaces: Final = _supported_interfaces(agent_card)
    if interfaces:
        return _url_of(interfaces[0])
    return None


def set_agent_card_url(agent_card: "AgentCard", url: str) -> None:
    """Set the agent endpoint URL on the resolved SDK card."""
    normalized: Final = url.rstrip("/") + "/"
    if hasattr(agent_card, "url"):
        agent_card.url = normalized

    interfaces: Final = getattr(agent_card, "supported_interfaces", None)
    if interfaces:
        interfaces[0].url = normalized


def fix_agent_card_url(agent_card: "AgentCard", base_url: str) -> "AgentCard":
    """
    Fix the agent card URL if it contains a localhost/internal address.

    Many A2A agents are deployed with agent cards that contain internal URLs
    like "http://0.0.0.0:8001/" or "http://localhost:8000/". This function
    replaces such URLs with the provided base_url.

    Args:
        agent_card: The agent card to fix
        base_url: The base URL to use as replacement

    Returns:
        The agent card with the URL fixed if necessary
    """
    card_url: Final = _url_of(agent_card)

    if card_url and is_localhost_or_internal_url(card_url):
        # Normalize base_url to ensure it ends with /
        fixed_url: Final = base_url.rstrip("/") + "/"
        agent_card.url = fixed_url

    interfaces: Final = _supported_interfaces(agent_card)
    if interfaces:
        interface_url: Final = _url_of(interfaces[0])
        if interface_url and is_localhost_or_internal_url(interface_url):
            interfaces[0].url = base_url.rstrip("/") + "/"

    return agent_card


def _advertised_endpoints(agent_card: "AgentCard") -> tuple[str, ...]:
    """Every interface URL of the card; the SDK folds a 0.3 card's ``url`` and ``additionalInterfaces`` into ``supported_interfaces``."""
    interfaces: Final = _supported_interfaces(agent_card) or ()
    urls: Final = (_url_of(agent_card), *(_url_of(interface) for interface in interfaces))
    return tuple(url.rstrip("/") for url in urls if url)


def _covers(endpoint: str, agent_url: str) -> bool:
    """True when ``endpoint`` is ``agent_url`` or a path prefix of it (``http://h`` covers ``http://h/jsonrpc``)."""
    agent: Final = agent_url.rstrip("/")
    return agent == endpoint or agent.startswith(f"{endpoint}/")


def _as_reached_from_the_proxy(endpoint: str, agent_url: str) -> str:
    """Read a loopback or internal HTTP endpoint, as agents often advertise, as the agent's own host."""
    parts: Final = urlsplit(endpoint)
    if parts.scheme not in ("http", "https") or not is_localhost_or_internal_url(endpoint):
        return endpoint
    agent: Final = urlsplit(agent_url)
    return parts._replace(scheme=agent.scheme, netloc=agent.netloc).geturl()


_RELATIVE_CARD_PATHS: Final = (AGENT_CARD_WELL_KNOWN_PATH, PREV_AGENT_CARD_WELL_KNOWN_PATH, FOUNDRY_AGENT_CARD_PATH)
_ORIGIN_CARD_PATHS: Final = (AGENT_CARD_WELL_KNOWN_PATH, PREV_AGENT_CARD_WELL_KNOWN_PATH)


class LiteLLMA2ACardResolver(_SdkCardResolver):
    """
    Custom A2A card resolver that supports multiple well-known paths.

    Extends the base A2ACardResolver to try, in order, relative to the agent URL:
    - /.well-known/agent-card.json (standard)
    - /.well-known/agent.json (previous/alternative)
    - /agentCard/v1.0

    and then, when the agent URL has a path (its JSON-RPC endpoint is a sub-path such as
    ``/jsonrpc``), the two well-known paths at the URL's origin, where A2A 1.0 places the card.
    The origin probes carry none of the agent's headers, since the public card at the well-known
    URI is unauthenticated by spec and the origin may host other applications. A card found there
    is accepted only when one of its interface URLs is the agent URL or a path prefix of it, so a
    host that serves several agents cannot hand this agent's messages and headers to another one.
    A loopback or internal interface host, such as the ``localhost`` an agent in a container
    advertises, is first rewritten to the agent URL's host, so no request goes to the proxy's own.
    """

    async def get_agent_card(
        self,
        relative_card_path: str | None = None,
        http_kwargs: Mapping[str, object] | None = None,
    ) -> "AgentCard":
        """Fetch the agent card, probing every known path when none is given."""
        if relative_card_path is not None:
            return await super().get_agent_card(
                relative_card_path=relative_card_path,
                http_kwargs=http_kwargs,
            )

        origin: Final = _agent_origin(self.base_url)
        return await self._get_agent_card_from_first_reachable_url(
            candidates=(
                *((self.base_url, path) for path in _RELATIVE_CARD_PATHS),
                *(((origin, path) for path in _ORIGIN_CARD_PATHS) if origin else ()),
            ),
            http_kwargs=http_kwargs,
            failures=(),
        )

    async def _get_agent_card_from_first_reachable_url(
        self,
        candidates: tuple[tuple[str, str], ...],
        http_kwargs: Mapping[str, object] | None,
        failures: tuple[tuple[str, Exception], ...],
    ) -> "AgentCard":
        if not candidates:
            raise A2AAgentCardDiscoveryError(
                base_url=self.base_url,
                failures=failures,
                status_code=_discovery_status_code(failures),
            )
        base_url, path = candidates[0]
        attempt: Final = path if base_url == self.base_url else f"{base_url}{path}"
        try:
            verbose_logger.debug("Attempting to fetch agent card from %s%s", base_url, path)
            return await self._get_agent_card_at(base_url, path, http_kwargs)
        except Exception as e:
            verbose_logger.debug("Failed to fetch agent card from %s%s: %s", base_url, path, e)
            return await self._get_agent_card_from_first_reachable_url(
                candidates=candidates[1:], http_kwargs=http_kwargs, failures=(*failures, (attempt, e))
            )

    async def _get_agent_card_at(
        self, base_url: str, path: str, http_kwargs: Mapping[str, object] | None
    ) -> "AgentCard":
        if base_url == self.base_url:
            return await super().get_agent_card(relative_card_path=path, http_kwargs=http_kwargs)
        origin_resolver: Final = _SdkCardResolver(httpx_client=self.httpx_client, base_url=base_url)
        card: Final = await origin_resolver.get_agent_card(relative_card_path=path)
        endpoints: Final = _advertised_endpoints(card)
        if not any(
            _covers(_as_reached_from_the_proxy(endpoint, self.base_url), self.base_url) for endpoint in endpoints
        ):
            raise A2AAgentCardError(
                message=(
                    f"the card at the origin advertises {endpoints!r}, none of which is the agent URL "
                    f"{self.base_url!r} or a path prefix of it"
                ),
                url=f"{base_url}{path}",
            )
        for interface in _supported_interfaces(card) or ():
            interface.url = _as_reached_from_the_proxy(interface.url, self.base_url)
        return card
