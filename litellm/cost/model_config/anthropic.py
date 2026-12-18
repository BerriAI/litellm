from pydantic import StrictBool

from litellm.cost.model_config.base import ChatModelCostMapConfig
from litellm.cost.price_fields import Price


class AnthropicChatModelCostMapConfig(ChatModelCostMapConfig):
    """A cost map row's `anthropic_chat_model_config`: what a Claude model does on every API that serves it.

    A default is what a new Claude model gets when its row leaves the key out. `model_fields_set` holds the keys
    the row wrote, so a row that writes `null` stays unset and a reader can prefer the row's flat value.
    """

    supports_function_calling: StrictBool | None = True
    supports_parallel_function_calling: StrictBool | None = True
    supports_pdf_input: StrictBool | None = True
    supports_reasoning: StrictBool | None = True
    supports_system_messages: StrictBool | None = True
    supports_vision: StrictBool | None = True
    supports_xhigh_reasoning_effort: StrictBool | None = True
    supports_none_reasoning_effort: StrictBool | None = False

    supports_adaptive_thinking: StrictBool | None = True
    supports_between_tools_thinking: StrictBool | None = None
    supports_forced_tool_use: StrictBool | None = None
    supports_legacy_thinking: StrictBool | None = None
    supports_output_config: StrictBool | None = None
    supports_per_turn_effort: StrictBool | None = True
    thinking_always_on: StrictBool | None = None
    thinking_on_by_default: StrictBool | None = True

    cache_creation_input_token_cost_above_100k_tokens: Price | None = None
    cache_creation_input_token_cost_above_1hr: Price | None = None
    cache_creation_input_token_cost_above_1hr_above_100k_tokens: Price | None = None
    cache_creation_input_token_cost_above_1hr_above_200k_tokens: Price | None = None
    cache_creation_input_token_cost_above_200k_tokens: Price | None = None
    cache_read_input_token_cost_above_100k_tokens: Price | None = None
    input_cost_per_second: Price | None = None
    input_cost_per_token_above_100k_tokens: Price | None = None
    output_cost_per_token_above_100k_tokens: Price | None = None
