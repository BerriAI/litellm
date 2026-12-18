from typing_extensions import ReadOnly

from litellm.cost.provider_config.base import BaseProviderConfig


class AnthropicProviderConfig(BaseProviderConfig, total=False):
    """A cost map row's `anthropic_provider_config`: what depends on the Anthropic API serving the model."""

    supports_compaction: ReadOnly[bool]
    supports_fast_mode: ReadOnly[bool]
    supports_speed: ReadOnly[bool]
    supports_thinking_cache_preservation: ReadOnly[bool]
