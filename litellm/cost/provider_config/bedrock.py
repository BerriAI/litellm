from typing import Literal

from typing_extensions import ReadOnly, Required, TypedDict

from litellm.cost.provider_config.base import BaseProviderConfig


class BedrockTokenCountModel(TypedDict, total=False):
    """The model whose provider token counter counts tokens for a Bedrock row."""

    model: Required[ReadOnly[str]]
    litellm_provider: ReadOnly[str]
    region: ReadOnly[str]


class BedrockProviderConfig(BaseProviderConfig, total=False):
    """A cost map row's `bedrock_provider_config`: what depends on Amazon Bedrock serving the model."""

    converse_reasoning_signer: ReadOnly[str]
    converse_supports_strict_tools: ReadOnly[bool]
    invoke_takes_openai_chat_body: ReadOnly[bool]
    output_config_effort_ceiling: ReadOnly[Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]]
    supports_all_json_schema_keywords: ReadOnly[bool]
    supports_chat_completions_minimal_reasoning_effort: ReadOnly[bool]
    supports_compaction: ReadOnly[bool]
    supports_converse_cache_point: ReadOnly[bool]
    supports_converse_reasoning_effort_block: ReadOnly[bool]
    supports_converse_tool_result_images: ReadOnly[bool]
    supports_embedding_image_input: ReadOnly[bool]
    supports_image_input: ReadOnly[bool]
    supports_invoke_messages: ReadOnly[bool]
    supports_invoke_prompt: ReadOnly[bool]
    supports_logit_bias: ReadOnly[bool]
    supports_native_structured_output_by_default: ReadOnly[bool]
    supports_openai_prompt_cache_breakpoint: ReadOnly[bool]
    supports_parallel_tool_use_config: ReadOnly[bool]
    supports_regex_lookaround: ReadOnly[bool]
    supports_runtime_chat_completions_inline_reasoning: ReadOnly[bool]
    supports_runtime_chat_completions_response_format: ReadOnly[bool]
    supports_runtime_chat_completions_tools_with_reasoning: ReadOnly[bool]
    supports_stop_sequences: ReadOnly[bool]
    supports_thinking_cache_preservation: ReadOnly[bool]
    supports_tool_cache_point: ReadOnly[bool]
    supports_tool_schema_defs: ReadOnly[bool]
    token_count_model: ReadOnly[BedrockTokenCountModel]
    token_count_tokenizer: ReadOnly[Literal["kimi_k3"]]
    use_openai_responses_path: ReadOnly[bool]
