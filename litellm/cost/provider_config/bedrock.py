from typing import Literal

from pydantic import BaseModel, ConfigDict

from litellm.cost.provider_config.base import BaseProviderConfig


class BedrockTokenCountModel(BaseModel):
    """The model whose provider token counter counts tokens for a Bedrock row."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str
    litellm_provider: str | None = None
    region: str | None = None


class BedrockProviderConfig(BaseProviderConfig):
    """A cost map row's `bedrock_provider_config`: what depends on Amazon Bedrock serving the model."""

    converse_reasoning_signer: str | None = None
    converse_supports_strict_tools: bool | None = None
    invoke_takes_openai_chat_body: bool | None = None
    output_config_effort_ceiling: Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"] | None = None
    supports_all_json_schema_keywords: bool | None = None
    supports_chat_completions_minimal_reasoning_effort: bool | None = None
    supports_compaction: bool | None = None
    supports_converse_cache_point: bool | None = None
    supports_converse_reasoning_effort_block: bool | None = None
    supports_converse_tool_result_images: bool | None = None
    supports_embedding_image_input: bool | None = None
    supports_image_input: bool | None = None
    supports_invoke_messages: bool | None = None
    supports_invoke_prompt: bool | None = None
    supports_logit_bias: bool | None = None
    supports_native_structured_output_by_default: bool | None = None
    supports_openai_prompt_cache_breakpoint: bool | None = None
    supports_parallel_tool_use_config: bool | None = None
    supports_regex_lookaround: bool | None = None
    supports_runtime_chat_completions_inline_reasoning: bool | None = None
    supports_runtime_chat_completions_response_format: bool | None = None
    supports_runtime_chat_completions_tools_with_reasoning: bool | None = None
    supports_stop_sequences: bool | None = None
    supports_thinking_cache_preservation: bool | None = None
    supports_tool_cache_point: bool | None = None
    supports_tool_schema_defs: bool | None = None
    token_count_model: BedrockTokenCountModel | None = None
    token_count_tokenizer: Literal["kimi_k3"] | None = None
    use_openai_responses_path: bool | None = None
