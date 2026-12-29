from litellm.cost.price_fields import DiscountMultiplier, Multiplier, Price
from litellm.cost.provider_config.base import BaseProviderCostMapConfig


class OpenAIProviderCostMapConfig(BaseProviderCostMapConfig):
    """A cost map row's `openai_provider_config`: what depends on the OpenAI API serving the model."""

    background_completion_window_discount_multiplier_2h: DiscountMultiplier | None = None
    background_completion_window_discount_multiplier_8h: DiscountMultiplier | None = None
    cache_creation_input_token_cost_above_272k_tokens_batches: Price | None = None
    cache_creation_input_token_cost_above_272k_tokens_decisions: Price | None = None
    cache_creation_input_token_cost_decisions: Price | None = None
    cache_read_input_image_token_cost_batches: Price | None = None
    cache_read_input_token_cost_above_272k_tokens_decisions: Price | None = None
    cache_read_input_token_cost_decisions: Price | None = None
    fedramp_uplift_multiplier: Multiplier | None = None
    input_cost_per_token_above_272k_tokens_decisions: Price | None = None
    input_cost_per_token_decisions: Price | None = None
    output_cost_per_token_above_272k_tokens_decisions: Price | None = None
    output_cost_per_token_decisions: Price | None = None
    regional_processing_uplift_multiplier_eu: Multiplier | None = None
    regional_processing_uplift_multiplier_us: Multiplier | None = None
