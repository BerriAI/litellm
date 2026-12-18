from pydantic import StrictBool

from litellm.cost.provider_config.base import BaseProviderConfig


class AnthropicProviderConfig(BaseProviderConfig):
    """A cost map row's `anthropic_provider_config`: what depends on the Anthropic API serving the model."""

    supports_compaction: StrictBool | None = None
    supports_fast_mode: StrictBool | None = None
    supports_speed: StrictBool | None = None
    supports_thinking_cache_preservation: StrictBool | None = None
