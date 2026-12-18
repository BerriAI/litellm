from pydantic import StrictBool

from litellm.cost.model_config.base import ChatModelCostMapConfig
from litellm.cost.price_fields import Price


class OpenAIChatModelCostMapConfig(ChatModelCostMapConfig):
    """A cost map row's `openai_chat_model_config`: what an OpenAI model does on every API that serves it.

    A default is what a new OpenAI model gets when its row leaves the key out. `model_fields_set` holds the keys
    the row wrote, so a row that writes `null` stays unset and a reader can prefer the row's flat value.
    """

    supports_reasoning: StrictBool | None = True

    reasoning_contexts: tuple[str, ...] | None = None
    reasoning_modes: tuple[str, ...] | None = None

    cache_creation_input_token_cost_above_12hr: Price | None = None
    cache_creation_input_token_cost_above_12hr_above_272k_tokens: Price | None = None
    cache_creation_input_token_cost_above_12hr_above_272k_tokens_batches: Price | None = None
    cache_creation_input_token_cost_above_12hr_above_272k_tokens_flex: Price | None = None
    cache_creation_input_token_cost_above_12hr_above_272k_tokens_priority: Price | None = None
    cache_creation_input_token_cost_above_12hr_above_272k_tokens_ultrafast: Price | None = None
    cache_creation_input_token_cost_above_12hr_batches: Price | None = None
    cache_creation_input_token_cost_above_12hr_flex: Price | None = None
    cache_creation_input_token_cost_above_12hr_priority: Price | None = None
    cache_creation_input_token_cost_above_12hr_ultrafast: Price | None = None
    cache_creation_input_token_cost_above_272k_tokens: Price | None = None
    cache_creation_input_token_cost_above_272k_tokens_flex: Price | None = None
    cache_creation_input_token_cost_above_272k_tokens_priority: Price | None = None
    cache_creation_input_token_cost_flex: Price | None = None
    cache_creation_input_token_cost_priority: Price | None = None
    cache_read_input_token_cost_above_272k_tokens: Price | None = None
    cache_read_input_token_cost_above_272k_tokens_flex: Price | None = None
    cache_read_input_token_cost_above_272k_tokens_priority: Price | None = None
    input_cost_per_token_above_272k_tokens: Price | None = None
    input_cost_per_token_above_272k_tokens_flex: Price | None = None
    input_cost_per_token_above_272k_tokens_priority: Price | None = None
    output_cost_per_token_above_272k_tokens: Price | None = None
    output_cost_per_token_above_272k_tokens_flex: Price | None = None
    output_cost_per_token_above_272k_tokens_priority: Price | None = None
