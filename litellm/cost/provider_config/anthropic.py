from litellm.cost.provider_config.base import BaseProviderConfig


class AnthropicProviderConfig(BaseProviderConfig):
    """A cost map row's `anthropic_provider_config`: what depends on the Anthropic API serving the model."""

    supports_compaction: bool | None = None
    supports_fast_mode: bool | None = None
    supports_speed: bool | None = None
    supports_thinking_cache_preservation: bool | None = None
