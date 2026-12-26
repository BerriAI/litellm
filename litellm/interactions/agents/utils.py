"""
Utility functions for the Agents API SDK.
"""

import re
from collections.abc import Iterable, Mapping
from typing import Final, Protocol

from litellm.litellm_core_utils.core_helpers import iter_items, require_attributes
from litellm.llms.base_llm.agents.transformation import BaseAgentsAPIConfig
from litellm.secret_managers.main import get_secret_str

_ENV_VAR_NAME_RE: Final = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class _SupportsItems(Protocol):
    def items(self) -> Iterable[tuple[object, object]]: ...


def resolve_agent_secret_ref(value: object) -> str | None:
    """Resolve an agent config string, expanding ``os.environ/<VAR>`` references."""
    if not isinstance(value, str):
        return None
    if value.startswith("os.environ/"):
        env_name: Final = value.removeprefix("os.environ/")
        if not _ENV_VAR_NAME_RE.fullmatch(env_name):
            raise ValueError("Agent os.environ/ reference must name a single valid environment variable")
        resolved: Final = get_secret_str(value)
        if resolved is not None and ("\r" in resolved or "\n" in resolved):
            raise ValueError(f"Resolved secret for os.environ/{env_name} contains invalid newline characters")
        return resolved
    if "\r" in value or "\n" in value:
        raise ValueError("Agent credential contains invalid newline characters")
    return value


def _resolve_static_header_value(value: object) -> str | None:
    if isinstance(value, str) and value.startswith("os.environ/"):
        return resolve_agent_secret_ref(value)
    if value is None:
        return None
    text: Final = str(value)
    if "\r" in text or "\n" in text:
        raise ValueError("Agent static header contains invalid newline characters")
    return text


def merge_agent_headers(
    *,
    dynamic_headers: Mapping[str, str] | None = None,
    static_headers: object = None,
) -> dict[str, str] | None:
    """Merge outbound HTTP headers for A2A agent calls.

    Merge rules:
    - Start with ``dynamic_headers`` (values extracted from the incoming client request).
    - Overlay ``static_headers`` (admin-configured per agent).
    - Comparison is case-insensitive (HTTP headers are case-insensitive), so a
      static ``Authorization`` strips any dynamic ``authorization`` before the
      static value is written. The static side's casing is preserved.

    If both contain the same header (case-insensitively), ``static_headers`` wins.
    """
    merged: dict[str, str] = {}

    if dynamic_headers:
        merged.update(
            {str(k): str(v) for k, v in dynamic_headers.items() if str(k).lower() != "host"}
        )

    if static_headers:
        static_lower: Final = {str(k).lower() for k in iter_items(static_headers)}
        merged = {k: v for k, v in merged.items() if k.lower() not in static_lower}
        merged.update(
            {
                str(k): resolved
                for k, v in require_attributes(static_headers, _SupportsItems, "items").items()
                if (resolved := _resolve_static_header_value(v)) is not None
            }
        )

    return merged or None


def get_provider_agents_api_config(
    custom_llm_provider: str | None,
) -> BaseAgentsAPIConfig | None:
    """
    Return a provider-specific BaseAgentsAPIConfig if the provider has a
    native agent-creation API, or None otherwise.
    """
    from litellm.types.utils import LlmProviders

    if custom_llm_provider == LlmProviders.GEMINI.value:
        from litellm.llms.gemini.agents.transformation import GeminiAgentsConfig

        return GeminiAgentsConfig()
    return None
