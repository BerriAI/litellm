"""Opt-in support for independently distributed LiteLLM providers."""

import re
from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError, distribution
from typing import Annotated, Final

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

import litellm
from litellm.llms.custom_llm import CustomLLM
from litellm.llms.openai_like.json_loader import JSONProviderRegistry
from litellm.types.utils import LlmProvidersSet
from litellm.utils import custom_llm_setup

_GROUP: Final = "litellm.providers.v1"


class PluginRates(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False, strict=True)

    input_cost_per_token: float = Field(ge=0)
    output_cost_per_token: float = Field(ge=0)


class ProviderMetadata(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    display_name: str | None = Field(default=None, min_length=1, max_length=100)
    logo: str | None = Field(default=None, max_length=65536, pattern=r"^data:image/png;base64,[A-Za-z0-9+/]+=*$")
    models: Mapping[Annotated[str, StringConstraints(pattern=r"^[^\s/*][^\s*]*$")], PluginRates | None] = Field(
        default_factory=dict
    )
    api_key_required: bool = False


def plugin_metadata(handler: CustomLLM) -> ProviderMetadata:
    return ProviderMetadata.model_validate(getattr(handler, "litellm_provider_metadata", {}))


def load_provider_plugin(provider: str, package: str) -> CustomLLM:
    """Resolve one provider from the operator-selected Python distribution."""
    if not re.fullmatch(r"[a-z][a-z0-9_-]*", provider):
        raise ValueError(f"Invalid provider prefix {provider!r}")
    if provider in LlmProvidersSet or JSONProviderRegistry.exists(provider):
        raise ValueError(f"Provider {provider!r} is built into LiteLLM")
    if not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?", package):
        raise ValueError(f"Expected an installed distribution name, got {package!r}")
    try:
        installed: Final = distribution(package)
    except PackageNotFoundError as exc:
        raise ValueError(f"Install {package!r} in LiteLLM's Python environment to use {provider!r}") from exc

    entries: Final = tuple(installed.entry_points.select(group=_GROUP, name=provider))
    if len(entries) != 1:
        raise ValueError(f"Expected one {_GROUP} entry named {provider!r} in {package!r}, found {len(entries)}")
    handler: Final = _validate_handler(entries[0].load(), package, provider)
    metadata: Final = plugin_metadata(handler)
    rates: Final = {
        f"{provider}/{name}": {"litellm_provider": provider, "mode": "chat", **price.model_dump()}
        for name, price in metadata.models.items()
        if price is not None
    }
    if rates:
        litellm.register_model(model_cost=rates, custom_llm_provider=provider)
    return handler


def _validate_handler(handler: object, package: str, provider: str) -> CustomLLM:
    if not isinstance(handler, CustomLLM):
        raise TypeError(f"{package!r} must export a CustomLLM instance for {provider!r}")
    return handler


def register_provider_plugin(provider: str, package: str) -> None:
    """Enable a trusted installed plugin at SDK startup, before serving requests."""
    if any(item["provider"] == provider for item in litellm.custom_provider_map):
        raise ValueError(f"Provider {provider!r} is already registered")
    handler: Final = load_provider_plugin(provider, package)
    litellm.custom_provider_map = [
        *litellm.custom_provider_map,
        {"provider": provider, "custom_handler": handler, "is_plugin": True},
    ]
    custom_llm_setup()
