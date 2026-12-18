from pydantic import StrictBool

from litellm.cost.provider_config.base import BaseProviderCostMapConfig


class AnthropicProviderCostMapConfig(BaseProviderCostMapConfig):
    """A cost map row's `anthropic_provider_config`: what depends on the Anthropic API serving the model.

    A default is what a new model on the Anthropic API gets when its row leaves the key out. `model_fields_set` holds the keys
    the row wrote, so a row that writes `null` stays unset and a reader can prefer the row's flat value.
    """

    supports_mid_conversation_system: StrictBool | None = True
    supports_prompt_caching: StrictBool | None = True
    supports_response_schema: StrictBool | None = True
    supports_tool_choice: StrictBool | None = True
    supports_tool_search: StrictBool | None = True

    supports_compaction: StrictBool | None = None
    supports_fast_mode: StrictBool | None = None
    supports_speed: StrictBool | None = None
    supports_thinking_cache_preservation: StrictBool | None = None
