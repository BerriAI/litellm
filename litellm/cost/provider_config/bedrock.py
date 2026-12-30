from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, StrictBool

from litellm.cost.price_fields import Price
from litellm.cost.provider_config.base import BaseProviderCostMapConfig


class BedrockTokenCountModel(BaseModel):
    """The model whose provider token counter counts tokens for a Bedrock row."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str
    litellm_provider: str | None = None
    region: str | None = None


class BedrockProviderCostMapConfig(BaseProviderCostMapConfig):
    """A cost map row's `bedrock_provider_config`: what depends on Amazon Bedrock serving the model."""

    converse_reasoning_signer: str | None = None
    converse_supports_strict_tools: StrictBool | None = None
    invoke_takes_openai_chat_body: StrictBool | None = None
    output_config_effort_ceiling: Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"] | None = None
    supports_all_json_schema_keywords: StrictBool | None = None
    supports_chat_completions_minimal_reasoning_effort: StrictBool | None = None
    supports_compaction: StrictBool | None = None
    supports_converse_cache_point: StrictBool | None = None
    supports_converse_cache_point_after_non_pdf_document: StrictBool | None = None
    supports_converse_reasoning_effort_block: StrictBool | None = None
    supports_converse_tool_max_items_above_10000: StrictBool | None = None
    supports_converse_tool_result_images: StrictBool | None = None
    supports_converse_tool_result_status: StrictBool | None = None
    supports_converse_ultrafast_service_tier: StrictBool | None = None
    supports_converse_unsigned_reasoning_replay: StrictBool | None = None
    supports_embedding_image_input: StrictBool | None = None
    supports_image_input: StrictBool | None = None
    supports_invoke_messages: StrictBool | None = None
    supports_invoke_prompt: StrictBool | None = None
    supports_logit_bias: StrictBool | None = None
    supports_native_structured_output_by_default: StrictBool | None = None
    supports_openai_prompt_cache_breakpoint: StrictBool | None = None
    supports_parallel_tool_use_config: StrictBool | None = None
    supports_regex_lookaround: StrictBool | None = None
    supports_runtime_chat_completions_inline_reasoning: StrictBool | None = None
    supports_runtime_chat_completions_response_format: StrictBool | None = None
    supports_runtime_chat_completions_tools_with_reasoning: StrictBool | None = None
    supports_stop_sequences: StrictBool | None = None
    supports_thinking_cache_preservation: StrictBool | None = None
    supports_tool_cache_point: StrictBool | None = None
    supports_tool_call_streaming: StrictBool | None = None
    supports_tool_schema_defs: StrictBool | None = None
    token_count_model: BedrockTokenCountModel | None = None
    token_count_tokenizer: Literal["kimi_k3"] | None = None
    use_openai_responses_path: StrictBool | None = None

    cost_per_second: Price | None = None
    guardrail_cost_per_unit: Mapping[str, Price] | None = None
