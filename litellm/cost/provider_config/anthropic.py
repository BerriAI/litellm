from pydantic import StrictBool

from litellm.cost.provider_config.base import BaseProviderConfig


class AnthropicProviderConfig(BaseProviderConfig):
    """A cost map row's `anthropic_provider_config`: what depends on the Anthropic API serving the model.

    A key defaults only where one value holds for every model the Anthropic API serves. `model_fields_set`
    holds the keys the row wrote, so a reader can prefer the row's flat value over a default.
    """

    supports_native_structured_output: StrictBool | None = True
    supports_prompt_caching: StrictBool | None = True
    supports_response_schema: StrictBool | None = True
    supports_tool_choice: StrictBool | None = True

    supports_compaction: StrictBool | None = None
    supports_fast_mode: StrictBool | None = None
    supports_speed: StrictBool | None = None
    supports_thinking_cache_preservation: StrictBool | None = None
