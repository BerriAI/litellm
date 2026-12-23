"""
Centralized manager for Anthropic beta headers across different providers.

This module provides utilities to:
1. Load beta header configuration from JSON (mapping of supported headers per provider)
2. Filter and map beta headers based on provider support
3. Handle provider-specific header name mappings (e.g., advanced-tool-use -> tool-search-tool)
4. Support remote fetching and caching similar to model cost map

Design:
- JSON config contains mapping of beta headers for each provider
- Keys are input header names, values are provider-specific header names (or null if unsupported)
- Only headers present in mapping keys with non-null values can be forwarded
- This enforces stricter validation than the previous unsupported list approach

Configuration can be loaded from:
- Remote URL (default): Fetches from GitHub repository
- Local file: Set LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS=True to use bundled config only

Environment Variables:
- LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS: Set to "True" to disable remote fetching
- LITELLM_ANTHROPIC_BETA_HEADERS_URL: Custom URL for remote config (optional)
"""

import asyncio
import json
import os
import threading
from collections.abc import Mapping, MutableMapping
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from importlib.resources import files
from typing import Final, Literal, TypeAlias, TypeVar
from urllib.parse import urlparse

import httpx
from pydantic import TypeAdapter

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.offline_mode import is_offline_mode
from litellm.types.llms.anthropic import ANTHROPIC_BETA_HEADER_VALUES

# Cache for the loaded configuration
_BETA_HEADERS_CONFIG: dict[str, object] | None = None
_BETA_HEADERS_CONFIG_LOCK: Final = threading.Lock()
_BETA_HEADERS_CONFIG_LOADER: Final = ThreadPoolExecutor(max_workers=1, thread_name_prefix="litellm-beta-headers-config")
_BACKGROUND_LOAD_IN_FLIGHT: Final = threading.Lock()

BetaHeadersConfig: TypeAlias = Mapping[str, str | Mapping[str, str | None]]
_BETA_HEADERS_CONFIG_ADAPTER: Final = TypeAdapter(BetaHeadersConfig)
_DECODED_JSON: Final = TypeAdapter(object)

BetaPlacement: TypeAlias = Literal["header", "body"]
_HEADER_ONLY_COLUMN_SUFFIX: Final = "_header_only"
_DANGEROUS_TOOL_USE_BETA_PREFIX: Final = "dangerous-tool-use-"
_HeadersT = TypeVar("_HeadersT", bound=MutableMapping[str, str])


class GetAnthropicBetaHeadersConfig:
    """
    Handles fetching, validating, and loading the Anthropic beta headers configuration.

    Similar to GetModelCostMap, this class manages the lifecycle of the beta headers
    configuration with support for remote fetching and local fallback.
    """

    @staticmethod
    def load_local_beta_headers_config() -> dict[str, object]:
        """Load the local backup beta headers config bundled with the package."""
        try:
            content: Final = json.loads(
                files("litellm").joinpath("anthropic_beta_headers_config.json").read_text(encoding="utf-8")
            )
            return content
        except Exception as e:
            verbose_logger.error("Failed to load local beta headers config: %s", e)
            # Return empty config as fallback
            return {
                "anthropic": {},
                "azure_ai": {},
                "bedrock": {},
                "bedrock_converse": {},
                "vertex_ai": {},
                "provider_aliases": {},
            }

    @staticmethod
    def _check_is_valid_dict(fetched_config: object) -> bool:
        """Check if fetched config is a non-empty dict with expected structure."""
        if not isinstance(fetched_config, dict):
            verbose_logger.warning(
                "LiteLLM: Fetched beta headers config is not a dict (type=%s). Falling back to local backup.",
                type(fetched_config).__name__,
            )
            return False

        if len(fetched_config) == 0:
            verbose_logger.warning(
                "LiteLLM: Fetched beta headers config is empty. Falling back to local backup.",
            )
            return False

        # Check for at least one provider key
        provider_keys: Final = [
            "anthropic",
            "azure_ai",
            "bedrock",
            "bedrock_converse",
            "vertex_ai",
        ]
        has_provider: Final = any(key in fetched_config for key in provider_keys)

        if not has_provider:
            verbose_logger.warning(
                "LiteLLM: Fetched beta headers config missing provider keys. Falling back to local backup.",
            )
            return False

        return True

    @classmethod
    def validate_beta_headers_config(cls, fetched_config: object) -> bool:
        """
        Validate the integrity of a fetched beta headers config.

        Returns True if all checks pass, False otherwise.
        """
        return cls._check_is_valid_dict(fetched_config)

    @staticmethod
    def fetch_remote_beta_headers_config(url: str, timeout: int = 5) -> object:
        """
        Fetch the beta headers config from a remote URL.

        Returns the parsed JSON dict. Raises on network/parse errors
        (caller is expected to handle).
        """
        response: Final = httpx.get(url, timeout=timeout)
        response.raise_for_status()
        return _DECODED_JSON.validate_python(response.json())


def get_beta_headers_config(url: str) -> dict[str, object]:
    """
    Public entry point — returns the beta headers config dict.

    1. If ``LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS`` is set, uses the local backup only.
    2. Otherwise fetches from ``url``, validates integrity, and falls back
       to the local backup on any failure.

    Args:
        url: URL to fetch the remote beta headers configuration from

    Returns:
        Dict containing the beta headers configuration
    """
    # Check if local-only mode is enabled
    if is_offline_mode() or os.getenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", "").lower() == "true":
        # verbose_logger.debug("Using local Anthropic beta headers config (LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS=True)")
        return GetAnthropicBetaHeadersConfig.load_local_beta_headers_config()

    try:
        content: Final = GetAnthropicBetaHeadersConfig.fetch_remote_beta_headers_config(url)
    except Exception as e:
        verbose_logger.warning(
            "LiteLLM: Failed to fetch remote beta headers config from %s: %s. Falling back to local backup.",
            url,
            str(e),
        )
        return GetAnthropicBetaHeadersConfig.load_local_beta_headers_config()

    # Validate the fetched config
    if not GetAnthropicBetaHeadersConfig.validate_beta_headers_config(fetched_config=content) or not isinstance(
        content, dict
    ):
        verbose_logger.warning(
            "LiteLLM: Fetched beta headers config failed integrity check. Using local backup instead. url=%s",
            url,
        )
        return GetAnthropicBetaHeadersConfig.load_local_beta_headers_config()

    return content


def _load_beta_headers_config() -> dict:
    """
    Load the beta headers configuration.
    Uses caching to avoid repeated fetches/file reads.

    This function is called by all public API functions and manages the global cache.

    Returns:
        Dict containing the beta headers configuration
    """
    global _BETA_HEADERS_CONFIG

    if _BETA_HEADERS_CONFIG is not None:
        return _BETA_HEADERS_CONFIG

    with _BETA_HEADERS_CONFIG_LOCK:
        if _BETA_HEADERS_CONFIG is not None:
            return _BETA_HEADERS_CONFIG

        from litellm import anthropic_beta_headers_url

        _BETA_HEADERS_CONFIG = get_beta_headers_config(url=anthropic_beta_headers_url)
        verbose_logger.debug("Loaded and cached beta headers config")

        return _BETA_HEADERS_CONFIG


async def aload_beta_headers_config() -> None:
    if _BETA_HEADERS_CONFIG is None:
        await asyncio.get_running_loop().run_in_executor(_BETA_HEADERS_CONFIG_LOADER, _load_beta_headers_config)


def loaded_beta_headers_config() -> Mapping[str, object] | None:
    return _BETA_HEADERS_CONFIG


def _cache_beta_headers_config() -> None:
    try:
        _load_beta_headers_config()
    finally:
        _BACKGROUND_LOAD_IN_FLIGHT.release()


def load_beta_headers_config_in_background() -> None:
    if _BETA_HEADERS_CONFIG is None and _BACKGROUND_LOAD_IN_FLIGHT.acquire(blocking=False):
        _ = _BETA_HEADERS_CONFIG_LOADER.submit(_cache_beta_headers_config)


@cache
def _bundled_beta_headers_config() -> BetaHeadersConfig:
    return _BETA_HEADERS_CONFIG_ADAPTER.validate_python(GetAnthropicBetaHeadersConfig.load_local_beta_headers_config())


def reload_beta_headers_config() -> dict[str, object]:
    """
    Force reload the beta headers configuration from source (remote or local).
    Clears the cache and fetches fresh configuration.

    Returns:
        Dict containing the newly loaded beta headers configuration
    """
    global _BETA_HEADERS_CONFIG
    _BETA_HEADERS_CONFIG = None
    verbose_logger.info("Reloading beta headers config (cache cleared)")
    return _load_beta_headers_config()


def get_provider_name(provider: str) -> str:
    """
    Resolve provider aliases to canonical provider names.

    Args:
        provider: Provider name (may be an alias)

    Returns:
        Canonical provider name
    """
    return _beta_provider_name(provider, _beta_column("provider_aliases"))


def _beta_provider_name(provider: str, aliases: str | Mapping[str, str | None] | None) -> str:
    alias: Final = aliases.get(provider) if isinstance(aliases, Mapping) else None
    return alias if isinstance(alias, str) else provider


def _beta_column(name: str) -> Mapping[str, str | None]:
    column: Final[Mapping[str, str | None]] = _load_beta_headers_config().get(name, {})
    return column


def _header_only_column(canonical_provider: str) -> Mapping[str, str | None]:
    return _beta_column(f"{canonical_provider}{_HEADER_ONLY_COLUMN_SUFFIX}")


def _provider_beta_mapping(provider: str, placement: BetaPlacement) -> Mapping[str, str | None]:
    canonical_provider: Final = get_provider_name(provider)
    column: Final = _beta_column(canonical_provider)
    header_only: Final = _header_only_column(canonical_provider)
    match placement:
        case "header":
            return {**column, **header_only}
        case "body":
            return {beta: name for beta, name in column.items() if beta not in header_only}


def get_header_only_betas(provider: str) -> frozenset[str]:
    header_only: Final = _header_only_column(get_provider_name(provider))
    return frozenset(beta for beta, name in header_only.items() if name is not None)


def has_beta_headers_config(provider: str) -> bool:
    config: Final = _bundled_beta_headers_config()
    canonical_provider: Final = _beta_provider_name(provider, config.get("provider_aliases"))
    return canonical_provider in config


def is_dangerous_tool_use_beta(beta: str) -> bool:
    return beta.startswith(_DANGEROUS_TOOL_USE_BETA_PREFIX)


def _forwards_unlisted_dangerous_tool_use_beta(
    beta: str, provider_mapping: Mapping[str, str | None], returns_safeguard_results: bool
) -> bool:
    default: Final = ANTHROPIC_BETA_HEADER_VALUES.DANGEROUS_TOOL_USE_2026_09_03.value
    return returns_safeguard_results and is_dangerous_tool_use_beta(beta) and provider_mapping.get(default) is not None


def filter_and_transform_beta_headers(
    beta_headers: list[str],
    provider: str,
    placement: BetaPlacement = "header",
    returns_safeguard_results: bool = True,
) -> list[str]:
    """
    Filter and transform beta headers based on provider's mapping configuration.

    This function:
    1. Only allows headers that are present in the provider's mapping keys
    2. Filters out headers with null values (unsupported)
    3. Maps headers to provider-specific names (e.g., advanced-tool-use -> tool-search-tool)

    Args:
        beta_headers: List of Anthropic beta header values
        provider: Provider name (e.g., "anthropic", "bedrock", "vertex_ai")
        placement: Whether the betas travel as the anthropic-beta header or the anthropic_beta body field
        returns_safeguard_results: Whether the route hands safeguard_results back to the caller, which is
            what lets a dangerous-tool-use value the mapping does not list through

    Returns:
        List of filtered and transformed beta headers for the provider
    """
    if not beta_headers:
        return []

    provider_mapping: Final = _provider_beta_mapping(provider, placement)

    filtered_headers: Final[set[str]] = set()

    for header in beta_headers:
        header = header.strip()

        # Check if header is in the mapping
        if header not in provider_mapping and not _forwards_unlisted_dangerous_tool_use_beta(
            header, provider_mapping, returns_safeguard_results
        ):
            verbose_logger.debug(
                "Dropping unknown beta header '%s' for provider '%s' (not in mapping)", header, provider
            )
            continue

        # Get the mapped header value
        mapped_header = provider_mapping.get(header, header)

        # Skip if header is unsupported (null value)
        if mapped_header is None:
            verbose_logger.debug("Dropping unsupported beta header '%s' for provider '%s'", header, provider)
            continue

        # Add the mapped header
        filtered_headers.add(mapped_header)

    return sorted(list(filtered_headers))


def is_beta_header_supported(
    beta_header: str,
    provider: str,
) -> bool:
    """
    Check if a specific beta header is supported by a provider.

    Args:
        beta_header: The Anthropic beta header value
        provider: Provider name

    Returns:
        True if the header is in the mapping with a non-null value, False otherwise
    """
    config: Final = _load_beta_headers_config()
    provider = get_provider_name(provider)
    provider_mapping: Final = config.get(provider, {})

    # Header is supported if it's in the mapping and has a non-null value
    return beta_header in provider_mapping and provider_mapping[beta_header] is not None


def is_beta_header_supported_by_bundled_config(beta_header: str, provider: str) -> bool:
    config: Final = _bundled_beta_headers_config()
    canonical_provider: Final = _beta_provider_name(provider, config.get("provider_aliases"))
    provider_mapping: Final = config.get(canonical_provider, {})
    return isinstance(provider_mapping, Mapping) and provider_mapping.get(beta_header) is not None


def get_provider_beta_header(
    anthropic_beta_header: str,
    provider: str,
) -> str | None:
    """
    Get the provider-specific beta header name for a given Anthropic beta header.

    This function handles header transformations/mappings (e.g., advanced-tool-use -> tool-search-tool).

    Args:
        anthropic_beta_header: The Anthropic beta header value
        provider: Provider name

    Returns:
        The provider-specific header name if supported, or None if unsupported/unknown
    """
    config: Final = _load_beta_headers_config()
    provider = get_provider_name(provider)

    # Get the header mapping for this provider
    provider_mapping: Final = config.get(provider, {})

    # Check if header is in the mapping
    if anthropic_beta_header not in provider_mapping:
        return None

    # Return the mapped value (could be None if unsupported)
    return provider_mapping[anthropic_beta_header]


FOUNDRY_API_BASE_HOST_SUFFIXES: Final[tuple[str, ...]] = (
    "services.ai.azure.com",
    "openai.azure.com",
    "cognitiveservices.azure.com",
)


def is_foundry_api_base(api_base: str | None) -> bool:
    """Whether ``api_base`` points at an Azure AI Foundry host, where Claude is served by Microsoft."""
    if not api_base:
        return False
    host: Final = urlparse(api_base if "://" in api_base else f"https://{api_base}").hostname or ""
    return any(host == suffix or host.endswith(f".{suffix}") for suffix in FOUNDRY_API_BASE_HOST_SUFFIXES)


def resolve_beta_provider(provider: str, api_base: str | None = None) -> str:
    """
    Pick the beta allowlist row for one deployment, not one provider string.

    An ``anthropic`` deployment whose ``api_base`` is a Foundry host is served by Microsoft and
    gets the ``azure_ai`` row, since Foundry accepts a different set of betas than api.anthropic.com.
    """
    if provider == "anthropic" and is_foundry_api_base(api_base):
        return "azure_ai"
    return provider


def update_headers_with_filtered_beta(
    headers: _HeadersT,
    provider: str,
    api_base: str | None = None,
    keep: frozenset[str] = frozenset(),
    returns_safeguard_results: bool = True,
) -> _HeadersT:
    """
    Update headers dict by filtering and transforming anthropic-beta header values.
    Modifies the headers dict in place and returns it.

    Args:
        headers: Request headers dict (will be modified in place)
        provider: Provider name
        api_base: Deployment api_base, used to pick the allowlist row (Foundry hosts use ``azure_ai``)
        keep: Betas the routed model accepts, forwarded as sent whatever the row says
        returns_safeguard_results: Whether the route hands safeguard_results back to the caller

    Returns:
        Updated headers dict
    """
    existing_beta: Final = headers.get("anthropic-beta")
    if existing_beta is None:
        return headers

    # Parse existing beta headers
    beta_values: Final[tuple[str, ...]] = tuple(b.strip() for b in existing_beta.split(",") if b.strip())

    # Filter and transform based on provider
    filtered_beta_values: Final = tuple(
        dict.fromkeys(
            [
                *filter_and_transform_beta_headers(
                    beta_headers=[b for b in beta_values if b not in keep],
                    provider=resolve_beta_provider(provider, api_base),
                    returns_safeguard_results=returns_safeguard_results,
                ),
                *(b for b in beta_values if b in keep),
            ]
        )
    )

    # Update or remove the header
    if filtered_beta_values:
        headers["anthropic-beta"] = ",".join(filtered_beta_values)
    else:
        # Remove the header if no values remain
        headers.pop("anthropic-beta", None)

    return headers


def update_request_with_filtered_beta(
    headers: dict[str, str],
    request_data: dict,
    provider: str,
    api_base: str | None = None,
    returns_safeguard_results: bool = True,
) -> tuple[dict[str, str], dict[str, object]]:
    """
    Update both headers and request body beta fields based on provider support.
    Modifies both dicts in place and returns them.

    Args:
        headers: Request headers dict (will be modified in place)
        request_data: Request body dict (will be modified in place)
        provider: Provider name
        api_base: Deployment api_base, used to pick the allowlist row (Foundry hosts use ``azure_ai``)
        returns_safeguard_results: Whether the route hands safeguard_results back to the caller

    Returns:
        Tuple of (updated headers, updated request_data)
    """
    headers = update_headers_with_filtered_beta(
        headers=headers,
        provider=provider,
        api_base=api_base,
        returns_safeguard_results=returns_safeguard_results,
    )

    existing_body_betas: Final = request_data.get("anthropic_beta")
    if not existing_body_betas:
        return headers, request_data

    filtered_body_betas: Final = filter_and_transform_beta_headers(
        beta_headers=existing_body_betas,
        provider=resolve_beta_provider(provider, api_base),
        placement="body",
        returns_safeguard_results=returns_safeguard_results,
    )

    if filtered_body_betas:
        request_data["anthropic_beta"] = filtered_body_betas
    else:
        request_data.pop("anthropic_beta", None)

    return headers, request_data


def get_unsupported_headers(provider: str) -> list[str]:
    """
    Get all beta headers that are unsupported by a provider (have null values in mapping).

    Args:
        provider: Provider name

    Returns:
        List of unsupported Anthropic beta header names
    """
    config: Final = _load_beta_headers_config()
    provider = get_provider_name(provider)
    provider_mapping: Final = config.get(provider, {})

    # Return headers with null values
    return [header for header, value in provider_mapping.items() if value is None]
