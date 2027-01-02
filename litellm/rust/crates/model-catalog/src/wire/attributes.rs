use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

use litellm_cost::money::{DiscountMultiplier, Multiplier, UnitPrice};
use serde::de::{self, Deserializer};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{DateCause, Error, Repr};
use crate::vocabulary::{
    AudioFormat, EffortLevel, Endpoint, InputModality, Mode, OutputModality, VertexAiAudioApi,
};
use crate::wire::blocks::SearchContextCostPerQuery;
use crate::wire::lax::{Count, NumericCount};

macro_rules! attributes {
    ($($(#[$doc:meta])* $name:ident: $ty:ty $(as $via:ty)?),* $(,)?) => {
        /// The named, non-price fields of a catalog entry.
        #[derive(Clone, Debug, Default, PartialEq)]
        #[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
        pub struct Attributes {
            $($(#[$doc])* pub $name: Option<$ty>,)*
        }

        impl Attributes {
            pub(crate) fn read(
                &mut self,
                key: &str,
                value: &Value,
            ) -> Option<Result<(), serde_json::Error>> {
                match key {
                    $(stringify!($name) => Some(
                        attributes!(@read value, $ty $(, $via)?).map(|read| self.$name = Some(read)),
                    ),)*
                    _ => None,
                }
            }
        }
    };
    (@read $value:ident, $ty:ty) => {
        <$ty as Deserialize>::deserialize($value)
    };
    (@read $value:ident, $ty:ty, $via:ty) => {
        serde_with::de::DeserializeAsWrap::<$ty, $via>::deserialize($value)
            .map(serde_with::de::DeserializeAsWrap::into_inner)
    };
}

attributes! {
    /// Model this row is another name for; such a row carries no other key.
    alias_of: String,
    /// Other names this entry is served under.
    aliases: Vec<String>,
    /// What a Claude model does on every API that serves it.
    anthropic_chat_model_config: AnthropicChatModelCostMapConfig,
    anthropic_computer_use_tool_type: ComputerToolVersion,
    /// What depends on the Anthropic API serving the model.
    anthropic_provider_config: AnthropicProviderCostMapConfig,
    audio_transcription_config: String,
    bedrock_converse_min_max_tokens: u64 as NumericCount,
    bedrock_converse_reasoning_signer: String,
    bedrock_converse_supports_sampling_params: bool,
    bedrock_converse_supports_seed: bool,
    bedrock_converse_supports_strict_tools: bool,
    bedrock_invoke_takes_openai_chat_body: bool,
    /// Highest reasoning effort the Bedrock output_config accepts for this model.
    bedrock_output_config_effort_ceiling: EffortLevel,
    /// What depends on Amazon Bedrock serving the model.
    bedrock_provider_config: BedrockProviderCostMapConfig,
    /// Whether Bedrock Converse takes a cachePoint right after a non-PDF document with no earlier cachePoint in its message.
    bedrock_supports_converse_cache_point_after_non_pdf_document: bool,
    /// Whether Bedrock Converse takes a tool schema `maxItems` above 10000 for this model.
    bedrock_supports_converse_tool_max_items_above_10000: bool,
    bedrock_supports_converse_tool_result_status: bool,
    /// Whether Bedrock Converse serves the ultrafast service tier for this model.
    bedrock_supports_converse_ultrafast_service_tier: bool,
    /// Whether Bedrock Converse takes the model's unsigned reasoning back as reasoningContent in history.
    bedrock_supports_converse_unsigned_reasoning_replay: bool,
    /// Native structured output by default when the row has no `supports_bedrock_native_structured_output_by_default`.
    bedrock_supports_native_structured_output_by_default_v2: bool,
    /// Whether Bedrock takes a ttl on prompt cache_control for this model. Without it, a 1h cache write price means it does.
    bedrock_supports_prompt_cache_ttl: bool,
    bedrock_supports_tool_call_streaming: bool,
    /// When an unforced Converse JSON tool tells the model to call it: `always`, `beside_caller_tools` or `never`.
    bedrock_uses_unforced_json_tool_ask: String,
    comment: String,
    /// Reasoning effort the provider applies when the request omits reasoning_effort. Gates whether a non-default temperature or the top_p/logprobs sampling params are accepted, which hold only when the effort resolves to 'none'.
    default_reasoning_effort: EffortLevel,
    /// Date the provider deprecates the model, YYYY-MM-DD.
    deprecation_date: IsoDate,
    elevenlabs_supports_realtime_dialogue: bool,
    /// What depends on Fireworks AI serving the model.
    fireworks_ai_provider_config: FireworksAiProviderCostMapConfig,
    gemini_audio_only_live: bool,
    /// What a Gemini model does on every API that serves it.
    gemini_chat_model_config: GeminiChatModelCostMapConfig,
    /// `imageConfig.aspectRatio` values the model takes on the API this row serves.
    gemini_image_aspect_ratios: Vec<GeminiImageAspectRatio>,
    /// `imageConfig.imageSize` tiers the model generates at on the API this row serves.
    gemini_image_sizes: Vec<GeminiImageSize>,
    /// Largest `imageSize` tier the model generates. A row without it tops out at 4K.
    gemini_max_image_size: GeminiImageSize,
    gemini_native_audio: bool,
    /// What depends on Google AI Studio serving the model.
    gemini_provider_config: GeminiProviderCostMapConfig,
    /// What a Gemini Live model does on every API that serves it.
    gemini_realtime_model_config: GeminiRealtimeModelCostMapConfig,
    gemini_requires_thought_signature: bool,
    /// Whether the model takes a `<width>x<height>` `imageConfig.imageSize` on the API this row serves.
    gemini_supports_custom_image_size: bool,
    gemini_supports_function_call_id: bool,
    gemini_supports_global_media_resolution: bool,
    gemini_supports_integer_enums: bool,
    gemini_supports_media_resolution: bool,
    gemini_supports_penalty_parameters: bool,
    gemini_supports_response_json_schema: bool,
    gemini_uses_thinking_level: bool,
    gemini_uses_v1alpha_api: bool,
    input_cost_per_token_cache_hit: UnitPrice,
    /// Databricks units, not USD.
    input_dbu_cost_per_token: Dbu,
    /// LiteLLM provider slug; one of https://docs.litellm.ai/docs/providers.
    litellm_provider: String,
    /// Maximum input plus output tokens of one request, when the provider counts both against one shared window.
    max_context_tokens: u64 as Count,
    /// Maximum prompt/context tokens the model accepts.
    max_input_tokens: u64 as Count,
    /// Maximum tokens the model can generate in one response.
    max_output_tokens: u64 as Count,
    /// Legacy field: max output tokens if the provider specifies it, else max input tokens.
    max_tokens: u64 as Count,
    /// Free-form notes about the entry (e.g. pricing derivation).
    metadata: BTreeMap<String, Value>,
    /// Input tokens billed per request even when the prompt is shorter.
    min_billed_input_tokens: u64 as Count,
    mistral_supports_expressiveness: bool,
    mistral_supports_phoneme_hints: bool,
    /// Primary API surface / task type of the model.
    mode: Mode,
    /// What an OpenAI model does on every API that serves it.
    openai_chat_model_config: OpenaiChatModelCostMapConfig,
    /// What depends on the OpenAI API serving the model.
    openai_provider_config: OpenaiProviderCostMapConfig,
    /// Whether OpenCode takes a replayed reasoning turn as thinking content parts for this model.
    opencode_supports_thinking_content_parts: bool,
    /// Databricks units, not USD.
    output_dbu_cost_per_token: Dbu,
    /// Embedding dimension for embedding models.
    output_vector_size: u64 as Count,
    /// Most prompt cache breakpoints a request may carry; absent means four.
    prompt_cache_max_breakpoints: u64 as Count,
    /// Smallest prefix the provider will actually cache; absent means the provider default applies.
    prompt_cache_min_tokens: u64 as Count,
    /// Provider-internal routing hints (e.g. bedrock_invocation_schema).
    provider_specific_entry: BTreeMap<String, Value>,
    reasoning_contexts: Vec<String>,
    /// Exact reasoning_effort levels this deployment accepts; wins over supports_* flags.
    reasoning_effort_levels: Vec<EffortLevel>,
    reasoning_modes: Vec<String>,
    /// Provider default requests-per-minute limit.
    rpm: u64 as Count,
    /// Grounded search requests the provider includes for free before search is billed.
    search_free_requests: SearchFreeRequests,
    /// URL of the provider pricing/model page this entry was taken from.
    source: String,
    /// Model the provider recommends migrating to before `deprecation_date`, as a catalog key when one exists.
    successor_model: String,
    /// Whether the provider keeps serving this name with `successor_model` after `deprecation_date` instead of shutting it down.
    routes_to_successor: bool,
    /// URL of the provider page or feed `deprecation_date` was read from.
    deprecation_source: String,
    /// Audio container formats the model can return.
    supported_audio_formats: Vec<AudioFormat>,
    /// OpenAI-style API routes this model can be called through, e.g. /v1/chat/completions.
    supported_endpoints: Vec<Endpoint>,
    /// Input modalities the model accepts.
    supported_modalities: Vec<InputModality>,
    /// Output modalities the model can produce.
    supported_output_modalities: Vec<OutputModality>,
    /// Cloud regions the model is available in ('global' or region ids).
    supported_regions: Vec<String>,
    thinking_always_on: bool,
    /// Whether the model thinks when the request carries no thinking param.
    thinking_on_by_default: bool,
    token_count_framing: u64 as NumericCount,
    token_count_host_rendered_tool_framing: u64 as NumericCount,
    token_count_host_tool_template: TokenCountHostToolTemplate,
    token_count_model: TokenCountModel,
    token_count_non_thinking_framing: u64 as NumericCount,
    token_count_responses_framing: u64 as NumericCount,
    /// The request fields this host reads to turn thinking on or off on a native /v1/responses request.
    token_count_responses_thinking_switches: Vec<TokenCountThinkingSwitch>,
    token_count_responses_tool_framing: u64 as NumericCount,
    token_count_thinking_framing: u64 as NumericCount,
    /// Whether a token count adds this host's thinking framing when the request does not turn thinking on or off.
    token_count_thinking_on_by_default: bool,
    /// The request fields this host reads to turn thinking on or off.
    token_count_thinking_switches: Vec<TokenCountThinkingSwitch>,
    token_count_tokenizer: TokenCountTokenizer,
    token_count_tool_call_framing: u64 as NumericCount,
    token_count_tool_framing: u64 as NumericCount,
    token_count_tool_template: TokenCountToolTemplate,
    token_count_user_turn_framing: u64 as NumericCount,
    /// Provider default tokens-per-minute limit.
    tpm: u64 as Count,
    use_openai_responses_path: bool,
    uses_embed_content: bool,
    vertex_ai_audio_api: VertexAiAudioApi,
    /// What depends on Vertex AI serving the model.
    vertex_ai_provider_config: VertexAiProviderCostMapConfig,
    vertex_ai_supports_speaker_labels_with_custom_vocabulary: bool,
    /// Whether web search is billed per query or per prompt.
    web_search_billing_unit: WebSearchBillingUnit,
    /// USD cost per call of the GA web_search tool, keyed by search context size, where it differs from search_context_cost_per_query.
    web_search_tool_cost_per_query: SearchContextCostPerQuery,
    /// Whether xAI takes `reasoning_effort: none` for this model.
    xai_supports_none_reasoning_effort: bool,
}

/// The model whose provider token counter counts tokens for this entry.
#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Eq, Hash)]
#[serde(deny_unknown_fields)]
pub struct TokenCountModel {
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub litellm_provider: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
}

/// Declares one provider's `<provider>_chat_model_config` object: the keys only that provider's models have.
/// An unknown key is an error, which `#[serde(flatten)]` of a shared struct could not keep.
macro_rules! chat_model_config {
    ($(#[$doc:meta])* $name:ident { $($field:ident: $ty:ty),* $(,)? }) => {
        $(#[$doc])*
        #[macro_rules_attribute::apply(crate::wire_type)]
        #[derive(Default)]
        #[allow(non_snake_case)]
        #[serde(deny_unknown_fields)]
        pub struct $name {
            $(
                #[serde(skip_serializing_if = "Option::is_none")]
                pub $field: Option<$ty>,
            )*
        }
    };
}

/// Declares one provider's `<provider>_provider_config` object: the keys only the API serving the model has.
/// An unknown key is an error, which `#[serde(flatten)]` of a shared struct could not keep.
macro_rules! provider_config {
    ($(#[$doc:meta])* $name:ident { $($field:ident: $ty:ty),* $(,)? }) => {
        $(#[$doc])*
        #[macro_rules_attribute::apply(crate::wire_type)]
        #[derive(Default)]
        #[serde(deny_unknown_fields)]
        pub struct $name {
            $(
                #[serde(skip_serializing_if = "Option::is_none")]
                pub $field: Option<$ty>,
            )*
        }
    };
}

chat_model_config! {
    /// A row's `gemini_chat_model_config`. An absent key leaves that behavior to the row's flat field or the model name.
    GeminiChatModelCostMapConfig {
        image_aspect_ratios: Vec<GeminiImageAspectRatio>,
        image_sizes: Vec<GeminiImageSize>,
        max_image_size: GeminiImageSize,
        requires_thought_signature: bool,
        supports_continuation: bool,
        supports_custom_image_size: bool,
        supports_function_call_id: bool,
        supports_image_size: bool,
        supports_integer_enums: bool,
        supports_media_in_tool_response: bool,
        supports_part_media_resolution: bool,
        supports_penalty_parameters: bool,
        supports_response_json_schema: bool,
        uses_thinking_level: bool,
        cache_read_input_audio_token_cost: UnitPrice,
        cache_read_input_audio_token_cost_priority: UnitPrice,
        cache_read_input_token_cost_above_200k_tokens_priority: UnitPrice,
        input_cost_per_audio_token_batches: UnitPrice,
        input_cost_per_audio_token_priority: UnitPrice,
        input_cost_per_character: UnitPrice,
        input_cost_per_image: UnitPrice,
        input_cost_per_image_token: UnitPrice,
        input_cost_per_token_above_200k_tokens_batches: UnitPrice,
        input_cost_per_token_above_200k_tokens_priority: UnitPrice,
        input_cost_per_video_per_second: UnitPrice,
        input_cost_per_video_token: UnitPrice,
        output_cost_per_image: UnitPrice,
        output_cost_per_reasoning_token: UnitPrice,
        output_cost_per_token_above_200k_tokens_batches: UnitPrice,
        output_cost_per_token_above_200k_tokens_priority: UnitPrice,
    }
}

/// A row's `gemini_realtime_model_config`. An absent key leaves that behavior to the row's flat field or the model name.
#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Default)]
#[serde(deny_unknown_fields)]
pub struct GeminiRealtimeModelCostMapConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_only_live: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub native_audio: Option<bool>,
}

provider_config! {
    /// A row's `gemini_provider_config`. An absent key leaves that behavior to the row's flat field or the model name.
    GeminiProviderCostMapConfig {
        cache_read_input_token_cost_above_200k_tokens_flex: UnitPrice,
        input_cost_per_audio_per_second_above_128k_tokens: UnitPrice,
        input_cost_per_character_above_128k_tokens: UnitPrice,
        input_cost_per_image_above_128k_tokens: UnitPrice,
        input_cost_per_video_per_second_above_128k_tokens: UnitPrice,
        output_cost_per_character_above_128k_tokens: UnitPrice,
        supports_logprobs: bool,
        supports_search_tools_with_functions: bool,
        supports_speech_metadata: bool,
        supports_url_context: bool,
        uses_v1alpha_api: bool,
    }
}

provider_config! {
    /// A row's `vertex_ai_provider_config`. An absent key leaves that behavior to the row's flat field.
    VertexAiProviderCostMapConfig {
        audio_api: VertexAiAudioApi,
        input_cost_per_audio_token_above_200k_tokens: UnitPrice,
        input_cost_per_audio_token_above_200k_tokens_batches: UnitPrice,
        input_cost_per_audio_token_above_200k_tokens_flex: UnitPrice,
        input_cost_per_audio_token_above_200k_tokens_priority: UnitPrice,
        input_cost_per_video_per_second_above_15s_interval: UnitPrice,
        input_cost_per_video_per_second_above_8s_interval: UnitPrice,
        regional_endpoint_uplift_multiplier: Multiplier,
        supported_audio_formats: Vec<AudioFormat>,
        supports_logprobs: bool,
        supports_search_tools_with_functions: bool,
        supports_speaker_labels_with_custom_vocabulary: bool,
        supports_speech_metadata: bool,
        supports_url_context: bool,
        uses_embed_content: bool,
    }
}

chat_model_config! {
    /// A row's `anthropic_chat_model_config`. An absent key leaves that behavior to the row's flat field.
    AnthropicChatModelCostMapConfig {
        computer_use_tool_type: ComputerToolVersion,
        supports_adaptive_thinking: bool,
        supports_between_tools_thinking: bool,
        supports_forced_tool_use: bool,
        supports_legacy_thinking: bool,
        supports_output_config: bool,
        supports_per_turn_effort: bool,
        thinking_always_on: bool,
        thinking_on_by_default: bool,
        cache_creation_input_token_cost_above_100k_tokens: UnitPrice,
        cache_creation_input_token_cost_above_1hr: UnitPrice,
        cache_creation_input_token_cost_above_1hr_above_100k_tokens: UnitPrice,
        cache_creation_input_token_cost_above_1hr_above_200k_tokens: UnitPrice,
        cache_creation_input_token_cost_above_200k_tokens: UnitPrice,
        cache_read_input_token_cost_above_100k_tokens: UnitPrice,
        input_cost_per_second: UnitPrice,
        input_cost_per_token_above_100k_tokens: UnitPrice,
        output_cost_per_token_above_100k_tokens: UnitPrice,
    }
}

provider_config! {
    /// A row's `anthropic_provider_config`. An absent key leaves that behavior to the row's flat field.
    AnthropicProviderCostMapConfig {
        supports_compaction: bool,
        supports_fast_mode: bool,
        supports_speed: bool,
        supports_thinking_cache_preservation: bool,
    }
}

provider_config! {
    /// A row's `bedrock_provider_config`. An absent key leaves that behavior to the row's flat field.
    BedrockProviderCostMapConfig {
        converse_reasoning_signer: String,
        converse_supports_strict_tools: bool,
        cost_per_second: UnitPrice,
        guardrail_cost_per_unit: BTreeMap<String, UnitPrice>,
        invoke_takes_openai_chat_body: bool,
        output_config_effort_ceiling: EffortLevel,
        supports_all_json_schema_keywords: bool,
        supports_chat_completions_minimal_reasoning_effort: bool,
        supports_compaction: bool,
        supports_converse_cache_point: bool,
        supports_converse_cache_point_after_non_pdf_document: bool,
        supports_converse_reasoning_effort_block: bool,
        supports_converse_tool_max_items_above_10000: bool,
        supports_converse_tool_result_images: bool,
        supports_converse_ultrafast_service_tier: bool,
        supports_converse_unsigned_reasoning_replay: bool,
        supports_embedding_image_input: bool,
        supports_image_input: bool,
        supports_invoke_messages: bool,
        supports_invoke_prompt: bool,
        supports_logit_bias: bool,
        supports_native_structured_output_by_default: bool,
        supports_openai_prompt_cache_breakpoint: bool,
        supports_parallel_tool_use_config: bool,
        supports_regex_lookaround: bool,
        supports_runtime_chat_completions_inline_reasoning: bool,
        supports_runtime_chat_completions_response_format: bool,
        supports_runtime_chat_completions_tools_with_reasoning: bool,
        supports_stop_sequences: bool,
        supports_thinking_cache_preservation: bool,
        supports_tool_cache_point: bool,
        supports_tool_call_streaming: bool,
        supports_tool_schema_defs: bool,
        token_count_model: TokenCountModel,
        token_count_tokenizer: TokenCountTokenizer,
        use_openai_responses_path: bool,
    }
}

provider_config! {
    /// A row's `fireworks_ai_provider_config`. An absent key leaves that behavior to the row's flat field.
    FireworksAiProviderCostMapConfig {
    }
}

chat_model_config! {
    /// A row's `openai_chat_model_config`. An absent key leaves that behavior to the row's flat field.
    OpenaiChatModelCostMapConfig {
        reasoning_contexts: Vec<String>,
        reasoning_modes: Vec<String>,
        cache_creation_input_token_cost_above_12hr: UnitPrice,
        cache_creation_input_token_cost_above_12hr_above_272k_tokens: UnitPrice,
        cache_creation_input_token_cost_above_12hr_above_272k_tokens_batches: UnitPrice,
        cache_creation_input_token_cost_above_12hr_above_272k_tokens_flex: UnitPrice,
        cache_creation_input_token_cost_above_12hr_above_272k_tokens_priority: UnitPrice,
        cache_creation_input_token_cost_above_12hr_above_272k_tokens_ultrafast: UnitPrice,
        cache_creation_input_token_cost_above_12hr_batches: UnitPrice,
        cache_creation_input_token_cost_above_12hr_flex: UnitPrice,
        cache_creation_input_token_cost_above_12hr_priority: UnitPrice,
        cache_creation_input_token_cost_above_12hr_ultrafast: UnitPrice,
        cache_creation_input_token_cost_above_272k_tokens: UnitPrice,
        cache_creation_input_token_cost_above_272k_tokens_flex: UnitPrice,
        cache_creation_input_token_cost_above_272k_tokens_priority: UnitPrice,
        cache_creation_input_token_cost_flex: UnitPrice,
        cache_creation_input_token_cost_priority: UnitPrice,
        cache_read_input_token_cost_above_272k_tokens: UnitPrice,
        cache_read_input_token_cost_above_272k_tokens_flex: UnitPrice,
        cache_read_input_token_cost_above_272k_tokens_priority: UnitPrice,
        input_cost_per_token_above_272k_tokens: UnitPrice,
        input_cost_per_token_above_272k_tokens_flex: UnitPrice,
        input_cost_per_token_above_272k_tokens_priority: UnitPrice,
        output_cost_per_token_above_272k_tokens: UnitPrice,
        output_cost_per_token_above_272k_tokens_flex: UnitPrice,
        output_cost_per_token_above_272k_tokens_priority: UnitPrice,
    }
}

provider_config! {
    /// A row's `openai_provider_config`. An absent key leaves that behavior to the row's flat field.
    OpenaiProviderCostMapConfig {
        background_completion_window_discount_multiplier_2h: DiscountMultiplier,
        background_completion_window_discount_multiplier_8h: DiscountMultiplier,
        cache_creation_input_token_cost_above_272k_tokens_batches: UnitPrice,
        cache_creation_input_token_cost_above_272k_tokens_decisions: UnitPrice,
        cache_creation_input_token_cost_decisions: UnitPrice,
        cache_read_input_image_token_cost_batches: UnitPrice,
        cache_read_input_token_cost_above_272k_tokens_decisions: UnitPrice,
        cache_read_input_token_cost_decisions: UnitPrice,
        fedramp_uplift_multiplier: Multiplier,
        input_cost_per_token_above_272k_tokens_decisions: UnitPrice,
        input_cost_per_token_decisions: UnitPrice,
        output_cost_per_token_above_272k_tokens_decisions: UnitPrice,
        output_cost_per_token_decisions: UnitPrice,
        regional_processing_uplift_multiplier_eu: Multiplier,
        regional_processing_uplift_multiplier_us: Multiplier,
    }
}

/// Free grounded search requests per period, shared across the models of one group.
#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Eq, Hash)]
#[serde(deny_unknown_fields)]
pub struct SearchFreeRequests {
    pub count: u64,
    pub period: FreeRequestPeriod,
    pub shared_group: String,
}

#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Copy, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum FreeRequestPeriod {
    Day,
    Month,
}

/// Local tokenizer that counts tokens for this entry.
#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Copy, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum TokenCountTokenizer {
    KimiK3,
}

/// A request field a host reads to turn thinking on or off.
#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Copy, Eq, Hash, strum::VariantArray)]
pub enum TokenCountThinkingSwitch {
    #[serde(rename = "reasoning_effort")]
    ReasoningEffort,
    #[serde(rename = "thinking")]
    Thinking,
    #[serde(rename = "reasoning.effort")]
    ReasoningObjectEffort,
    #[serde(rename = "reasoning.enabled")]
    ReasoningObjectEnabled,
    #[serde(rename = "chat_template_kwargs.thinking")]
    ChatTemplateThinking,
    #[serde(rename = "chat_template_kwargs.enable_thinking")]
    ChatTemplateEnableThinking,
    #[serde(rename = "chat_template_args.thinking")]
    ChatTemplateArgsThinking,
    #[serde(rename = "chat_template_args.enable_thinking")]
    ChatTemplateArgsEnableThinking,
}

/// Grok chat template whose tool rendering counts this entry's tools.
#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Copy, Eq, Hash, strum::VariantArray)]
pub enum TokenCountToolTemplate {
    #[serde(rename = "grok-4.1")]
    Grok41,
    #[serde(rename = "grok-4.3")]
    Grok43,
}

/// The chat template a host renders this entry's tools with, when it differs from the model's own.
#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Copy, Eq, Hash, strum::VariantArray)]
pub enum TokenCountHostToolTemplate {
    #[serde(rename = "grok-4.3-mantle")]
    Grok43Mantle,
}

/// A Gemini `imageConfig.aspectRatio` value.
#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Copy, Eq, Hash)]
pub enum GeminiImageAspectRatio {
    #[serde(rename = "1:1")]
    Square,
    #[serde(rename = "1:4")]
    OneByFour,
    #[serde(rename = "1:8")]
    OneByEight,
    #[serde(rename = "2:3")]
    TwoByThree,
    #[serde(rename = "3:2")]
    ThreeByTwo,
    #[serde(rename = "3:4")]
    ThreeByFour,
    #[serde(rename = "4:1")]
    FourByOne,
    #[serde(rename = "4:3")]
    FourByThree,
    #[serde(rename = "4:5")]
    FourByFive,
    #[serde(rename = "5:4")]
    FiveByFour,
    #[serde(rename = "8:1")]
    EightByOne,
    #[serde(rename = "9:16")]
    NineBySixteen,
    #[serde(rename = "16:9")]
    SixteenByNine,
    #[serde(rename = "21:9")]
    TwentyOneByNine,
}

/// A Gemini `imageConfig.imageSize` tier.
#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Copy, Eq, Hash)]
pub enum GeminiImageSize {
    #[serde(rename = "512")]
    Tier512,
    #[serde(rename = "1K")]
    Tier1K,
    #[serde(rename = "2K")]
    Tier2K,
    #[serde(rename = "4K")]
    Tier4K,
    #[serde(rename = "8K")]
    Tier8K,
}

/// Whether web search is billed per query or per prompt.
#[macro_rules_attribute::apply(crate::wire_type)]
#[derive(Copy, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum WebSearchBillingUnit {
    PerQuery,
    PerPrompt,
}

/// A non-negative amount of Databricks units.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct Dbu(f64);

impl Dbu {
    pub fn new(units: f64) -> Option<Self> {
        (units.is_finite() && units >= 0.0).then_some(Self(units))
    }
    pub fn get(self) -> f64 {
        self.0
    }
}

impl<'de> Deserialize<'de> for Dbu {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let units = f64::deserialize(deserializer)?;
        Self::new(units).ok_or_else(|| {
            de::Error::invalid_value(
                de::Unexpected::Float(units),
                &"a non-negative number of Databricks units",
            )
        })
    }
}

/// A Claude computer tool version, written `computer_` and a YYYYMMDD date.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(transparent)]
pub struct ComputerToolVersion(String);

impl<'de> Deserialize<'de> for ComputerToolVersion {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let version = String::deserialize(deserializer)?;
        let dated = version
            .strip_prefix("computer_")
            .is_some_and(|date| date.len() == 8 && date.bytes().all(|byte| byte.is_ascii_digit()));
        if dated {
            return Ok(Self(version));
        }
        Err(de::Error::invalid_value(
            de::Unexpected::Str(&version),
            &"a Claude computer tool version written computer_YYYYMMDD",
        ))
    }
}

/// A calendar date written YYYY-MM-DD.
#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    serde_with::DeserializeFromStr,
    serde_with::SerializeDisplay,
)]
pub struct IsoDate(pub time::Date);

impl FromStr for IsoDate {
    type Err = Error;

    fn from_str(date: &str) -> Result<Self, Self::Err> {
        let mut parts = date.split('-');
        let (Some(year), Some(month), Some(day), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return Err(Repr::InvalidDate { cause: None }.into());
        };
        if year.len() != 4 || month.len() != 2 || day.len() != 2 {
            return Err(Repr::InvalidDate { cause: None }.into());
        }
        let number = |part: &str| part.parse::<u8>().map_err(DateCause::from);
        let month = time::Month::try_from(number(month)?).map_err(DateCause::from)?;
        time::Date::from_calendar_date(year.parse().map_err(DateCause::from)?, month, number(day)?)
            .map(Self)
            .map_err(DateCause::from)
            .map_err(Error::from)
    }
}

impl fmt::Display for IsoDate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:04}-{:02}-{:02}",
            self.0.year(),
            u8::from(self.0.month()),
            self.0.day()
        )
    }
}

#[cfg(feature = "schema")]
mod schema {
    use std::borrow::Cow;

    use schemars::{JsonSchema, Schema, SchemaGenerator, json_schema};

    use super::{ComputerToolVersion, Dbu, IsoDate};

    impl JsonSchema for IsoDate {
        fn inline_schema() -> bool {
            true
        }
        fn schema_name() -> Cow<'static, str> {
            "IsoDate".into()
        }
        fn json_schema(_: &mut SchemaGenerator) -> Schema {
            json_schema!({
                "type": "string",
                "format": "date",
                "pattern": r"^\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])$"
            })
        }
    }

    impl JsonSchema for ComputerToolVersion {
        fn inline_schema() -> bool {
            true
        }
        fn schema_name() -> Cow<'static, str> {
            "ComputerToolVersion".into()
        }
        fn json_schema(_: &mut SchemaGenerator) -> Schema {
            json_schema!({"type": "string", "pattern": r"^computer_[0-9]{8}$"})
        }
    }

    impl JsonSchema for Dbu {
        fn inline_schema() -> bool {
            true
        }
        fn schema_name() -> Cow<'static, str> {
            "Dbu".into()
        }
        fn json_schema(_: &mut SchemaGenerator) -> Schema {
            json_schema!({"type": "number", "minimum": 0})
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    #[rstest]
    #[case::leap_day("2028-02-29", true)]
    #[case::not_a_leap_year("2026-02-29", false)]
    #[case::impossible_day("2026-02-31", false)]
    #[case::one_digit_month("2026-2-01", false)]
    #[case::extra_part("2026-02-01-01", false)]
    fn iso_dates_are_real_calendar_dates(#[case] text: &str, #[case] valid: bool) {
        assert_eq!(text.parse::<IsoDate>().is_ok(), valid);
    }

    #[rstest]
    #[case::count_written_as_text("max_tokens", json!("8192"), true)]
    #[case::negative_count("max_tokens", json!(-1), false)]
    #[case::known_mode("mode", json!("chat"), true)]
    #[case::unknown_mode("mode", json!("chatt"), false)]
    #[case::negative_dbu("input_dbu_cost_per_token", json!(-1), false)]
    #[case::successor_model("successor_model", json!("gpt-6-luna"), true)]
    #[case::successor_model_not_a_name("successor_model", json!(["gpt-6-luna"]), false)]
    #[case::routes_to_successor("routes_to_successor", json!(true), true)]
    #[case::routes_to_successor_not_a_flag("routes_to_successor", json!("yes"), false)]
    #[case::web_search_tool_cost_per_query("web_search_tool_cost_per_query", json!({"search_context_size_medium": 0.01}), true)]
    #[case::web_search_tool_cost_per_query_unknown_size("web_search_tool_cost_per_query", json!({"search_context_size_huge": 0.01}), false)]
    #[case::converse_min_max_tokens("bedrock_converse_min_max_tokens", json!(16), true)]
    #[case::converse_min_max_tokens_not_a_count("bedrock_converse_min_max_tokens", json!("16"), false)]
    #[case::reasoning_signer("bedrock_converse_reasoning_signer", json!("oai"), true)]
    #[case::reasoning_signer_not_a_name("bedrock_converse_reasoning_signer", json!(["oai"]), false)]
    #[case::invoke_chat_body("bedrock_invoke_takes_openai_chat_body", json!(true), true)]
    #[case::invoke_chat_body_not_a_flag("bedrock_invoke_takes_openai_chat_body", json!("yes"), false)]
    #[case::tool_result_status("bedrock_supports_converse_tool_result_status", json!(true), true)]
    #[case::tool_result_status_not_a_flag("bedrock_supports_converse_tool_result_status", json!("yes"), false)]
    #[case::bedrock_native_output_default_v2("bedrock_supports_native_structured_output_by_default_v2", json!(true), true)]
    #[case::bedrock_native_output_default_v2_not_a_flag("bedrock_supports_native_structured_output_by_default_v2", json!("false"), false)]
    #[case::prompt_cache_ttl("bedrock_supports_prompt_cache_ttl", json!(false), true)]
    #[case::prompt_cache_ttl_not_a_flag("bedrock_supports_prompt_cache_ttl", json!("yes"), false)]
    #[case::bedrock_tool_max_items("bedrock_supports_converse_tool_max_items_above_10000", json!(true), true)]
    #[case::bedrock_tool_max_items_not_a_flag("bedrock_supports_converse_tool_max_items_above_10000", json!("yes"), false)]
    #[case::bedrock_tool_max_items_in_provider_config("bedrock_provider_config", json!({"supports_converse_tool_max_items_above_10000": true}), true)]
    #[case::bedrock_unsigned_reasoning_replay("bedrock_supports_converse_unsigned_reasoning_replay", json!(true), true)]
    #[case::bedrock_unsigned_reasoning_replay_not_a_flag("bedrock_supports_converse_unsigned_reasoning_replay", json!("yes"), false)]
    #[case::bedrock_unsigned_reasoning_replay_in_provider_config("bedrock_provider_config", json!({"supports_converse_unsigned_reasoning_replay": true}), true)]
    #[case::unforced_json_tool_ask("bedrock_uses_unforced_json_tool_ask", json!("beside_caller_tools"), true)]
    #[case::unforced_json_tool_ask_not_a_name("bedrock_uses_unforced_json_tool_ask", json!(false), false)]
    #[case::gemini_thinking_level("gemini_uses_thinking_level", json!(false), true)]
    #[case::gemini_thinking_level_not_a_flag("gemini_uses_thinking_level", json!("yes"), false)]
    #[case::gemini_media_resolution("gemini_supports_media_resolution", json!(false), true)]
    #[case::gemini_media_resolution_not_a_flag("gemini_supports_media_resolution", json!("yes"), false)]
    #[case::gemini_global_media_resolution("gemini_supports_global_media_resolution", json!(true), true)]
    #[case::elevenlabs_realtime_dialogue("elevenlabs_supports_realtime_dialogue", json!(true), true)]
    #[case::elevenlabs_realtime_dialogue_not_a_flag("elevenlabs_supports_realtime_dialogue", json!("yes"), false)]
    #[case::opencode_thinking_content_parts("opencode_supports_thinking_content_parts", json!(true), true)]
    #[case::opencode_thinking_content_parts_not_a_flag("opencode_supports_thinking_content_parts", json!("yes"), false)]
    #[case::xai_none_reasoning_effort("xai_supports_none_reasoning_effort", json!(false), true)]
    #[case::xai_none_reasoning_effort_not_a_flag("xai_supports_none_reasoning_effort", json!("no"), false)]
    #[case::mistral_expressiveness("mistral_supports_expressiveness", json!(false), true)]
    #[case::mistral_phoneme_hints_not_a_flag("mistral_supports_phoneme_hints", json!("yes"), false)]
    #[case::gemini_image_aspect_ratios("gemini_image_aspect_ratios", json!(["1:1", "21:9"]), true)]
    #[case::gemini_image_aspect_ratios_unknown_ratio("gemini_image_aspect_ratios", json!(["7:3"]), false)]
    #[case::gemini_image_sizes("gemini_image_sizes", json!(["512", "1K"]), true)]
    #[case::gemini_image_sizes_none("gemini_image_sizes", json!([]), true)]
    #[case::gemini_image_sizes_unknown_tier("gemini_image_sizes", json!(["3K"]), false)]
    #[case::gemini_custom_image_size("gemini_supports_custom_image_size", json!(true), true)]
    #[case::gemini_custom_image_size_not_a_flag("gemini_supports_custom_image_size", json!("yes"), false)]
    #[case::gemini_max_image_size("gemini_max_image_size", json!("8K"), true)]
    #[case::gemini_max_image_size_unknown_tier("gemini_max_image_size", json!("16K"), false)]
    #[case::anthropic_chat_model_config("anthropic_chat_model_config", json!({"supports_adaptive_thinking": true, "thinking_always_on": false}), true)]
    #[case::anthropic_chat_model_config_empty("anthropic_chat_model_config", json!({}), true)]
    #[case::anthropic_chat_model_config_computer_use_tool_type("anthropic_chat_model_config", json!({"computer_use_tool_type": "computer_20250124"}), true)]
    #[case::anthropic_chat_model_config_later_computer_use_tool_type("anthropic_chat_model_config", json!({"computer_use_tool_type": "computer_20260801"}), true)]
    #[case::anthropic_chat_model_config_computer_use_tool_type_not_text("anthropic_chat_model_config", json!({"computer_use_tool_type": 20250124}), false)]
    #[case::anthropic_chat_model_config_misspelled_computer_use_tool_type("anthropic_chat_model_config", json!({"computer_use_tool_type": "computer_2025124"}), false)]
    #[case::anthropic_chat_model_config_provider_key("anthropic_chat_model_config", json!({"supports_mid_conversation_system": true}), false)]
    #[case::anthropic_chat_model_config_openai_key("anthropic_chat_model_config", json!({"reasoning_modes": ["pro"]}), false)]
    #[case::anthropic_chat_model_config_not_a_flag("anthropic_chat_model_config", json!({"supports_output_config": "yes"}), false)]
    #[case::anthropic_chat_model_config_key_every_model_has("anthropic_chat_model_config", json!({"supports_vision": true}), false)]
    #[case::anthropic_chat_model_config_not_an_object("anthropic_chat_model_config", json!(true), false)]
    #[case::anthropic_provider_config("anthropic_provider_config", json!({"supports_compaction": true, "supports_fast_mode": false}), true)]
    #[case::anthropic_provider_config_key_every_provider_has("anthropic_provider_config", json!({"supports_prompt_caching": true}), false)]
    #[case::anthropic_provider_config_empty("anthropic_provider_config", json!({}), true)]
    #[case::anthropic_provider_config_flat_name("anthropic_provider_config", json!({"supports_anthropic_compaction": true}), false)]
    #[case::anthropic_provider_config_model_key("anthropic_provider_config", json!({"supports_vision": true}), false)]
    #[case::bedrock_provider_config("bedrock_provider_config", json!({"converse_reasoning_signer": "oai", "output_config_effort_ceiling": "high", "supports_tool_cache_point": true, "token_count_model": {"model": "claude-x"}, "token_count_tokenizer": "kimi_k3", "use_openai_responses_path": true}), true)]
    #[case::bedrock_provider_config_empty("bedrock_provider_config", json!({}), true)]
    #[case::bedrock_provider_config_unknown_effort("bedrock_provider_config", json!({"output_config_effort_ceiling": "highest"}), false)]
    #[case::bedrock_provider_config_unknown_tokenizer("bedrock_provider_config", json!({"token_count_tokenizer": "other"}), false)]
    #[case::bedrock_provider_config_count_model_without_a_model("bedrock_provider_config", json!({"token_count_model": {"region": "us-east-1"}}), false)]
    #[case::bedrock_provider_config_flat_name("bedrock_provider_config", json!({"supports_bedrock_tool_cache_point": true}), false)]
    #[case::bedrock_provider_config_model_key("bedrock_provider_config", json!({"supports_vision": true}), false)]
    #[case::bedrock_provider_config_not_an_object("bedrock_provider_config", json!("converse"), false)]
    #[case::fireworks_ai_provider_config_empty("fireworks_ai_provider_config", json!({}), true)]
    #[case::fireworks_ai_provider_config_key_every_provider_has("fireworks_ai_provider_config", json!({"supports_tool_choice": true}), false)]
    #[case::fireworks_ai_provider_config_other_key("fireworks_ai_provider_config", json!({"supports_fast_mode": true}), false)]
    #[case::openai_chat_model_config("openai_chat_model_config", json!({"reasoning_contexts": ["all_turns"], "reasoning_modes": ["standard", "pro"]}), true)]
    #[case::openai_chat_model_config_empty("openai_chat_model_config", json!({}), true)]
    #[case::openai_chat_model_config_provider_key("openai_chat_model_config", json!({"supports_prompt_cache_breakpoint": true}), false)]
    #[case::openai_chat_model_config_anthropic_key("openai_chat_model_config", json!({"thinking_always_on": true}), false)]
    #[case::openai_chat_model_config_mode_not_a_list("openai_chat_model_config", json!({"reasoning_modes": "pro"}), false)]
    #[case::openai_chat_model_config_key_every_model_has("openai_chat_model_config", json!({"reasoning_effort_levels": ["low", "high"]}), false)]
    #[case::openai_provider_config_key_every_provider_has("openai_provider_config", json!({"supports_tool_search": true}), false)]
    #[case::openai_provider_config_empty("openai_provider_config", json!({}), true)]
    #[case::openai_provider_config_not_a_price("openai_provider_config", json!({"input_cost_per_token_decisions": "free"}), false)]
    #[case::anthropic_chat_model_config_prices("anthropic_chat_model_config", json!({"cache_creation_input_token_cost_above_1hr": 6e-6}), true)]
    #[case::anthropic_chat_model_config_price_written_as_whole_number("anthropic_chat_model_config", json!({"input_cost_per_second": 0}), true)]
    #[case::anthropic_chat_model_config_negative_price("anthropic_chat_model_config", json!({"input_cost_per_second": -1e-6}), false)]
    #[case::anthropic_chat_model_config_price_every_model_has("anthropic_chat_model_config", json!({"input_cost_per_token": 3e-6}), false)]
    #[case::anthropic_chat_model_config_openai_price("anthropic_chat_model_config", json!({"cache_creation_input_token_cost_above_12hr": 6e-6}), false)]
    #[case::openai_chat_model_config_prices("openai_chat_model_config", json!({"output_cost_per_token_above_272k_tokens": 2e-5, "cache_creation_input_token_cost_above_12hr": 4e-6}), true)]
    #[case::anthropic_chat_model_config_openai_tier_price("anthropic_chat_model_config", json!({"input_cost_per_token_above_272k_tokens": 6e-6}), false)]
    #[case::openai_chat_model_config_gemini_price("openai_chat_model_config", json!({"output_cost_per_reasoning_token": 6e-6}), false)]
    #[case::gemini_chat_model_config_anthropic_tier_price("gemini_chat_model_config", json!({"input_cost_per_token_above_100k_tokens": 6e-6}), false)]
    #[case::openai_chat_model_config_anthropic_price("openai_chat_model_config", json!({"cache_creation_input_token_cost_above_1hr": 6e-6}), false)]
    #[case::gemini_chat_model_config_prices("gemini_chat_model_config", json!({"input_cost_per_token_above_200k_tokens_priority": 4e-6, "output_cost_per_image": 0.04}), true)]
    #[case::gemini_chat_model_config_provider_price("gemini_chat_model_config", json!({"cache_read_input_token_cost_above_200k_tokens_flex": 1e-7}), false)]
    #[case::openai_provider_config_prices("openai_provider_config", json!({"fedramp_uplift_multiplier": 1.1, "input_cost_per_token_decisions": 1e-6}), true)]
    #[case::openai_provider_config_completion_window_discounts("openai_provider_config", json!({"background_completion_window_discount_multiplier_2h": 0.7, "background_completion_window_discount_multiplier_8h": 0.6}), true)]
    #[case::openai_provider_config_completion_window_uplift("openai_provider_config", json!({"background_completion_window_discount_multiplier_2h": 1.1}), false)]
    #[case::openai_provider_config_completion_window_free("openai_provider_config", json!({"background_completion_window_discount_multiplier_8h": 0}), false)]
    #[case::openai_provider_config_multiplier_below_one("openai_provider_config", json!({"fedramp_uplift_multiplier": 0.9}), false)]
    #[case::openai_provider_config_model_price("openai_provider_config", json!({"input_cost_per_token": 1e-6}), false)]
    #[case::vertex_ai_provider_config_prices("vertex_ai_provider_config", json!({"regional_endpoint_uplift_multiplier": 1.1}), true)]
    #[case::bedrock_provider_config_prices("bedrock_provider_config", json!({"cost_per_second": 0.001, "guardrail_cost_per_unit": {"contentPolicyUnits": 0.00015}}), true)]
    #[case::bedrock_provider_config_guardrail_price_not_a_table("bedrock_provider_config", json!({"guardrail_cost_per_unit": 0.00015}), false)]
    #[case::openai_provider_config_bedrock_key("openai_provider_config", json!({"use_openai_responses_path": true}), false)]
    #[case::gemini_chat_model_config("gemini_chat_model_config", json!({"supports_image_size": true, "uses_thinking_level": false}), true)]
    #[case::gemini_chat_model_config_image_limits("gemini_chat_model_config", json!({"image_aspect_ratios": ["16:9"], "image_sizes": ["1K"], "supports_custom_image_size": false}), true)]
    #[case::gemini_chat_model_config_max_image_size("gemini_chat_model_config", json!({"max_image_size": "8K"}), true)]
    #[case::gemini_chat_model_config_max_image_size_unknown_tier("gemini_chat_model_config", json!({"max_image_size": "8k"}), false)]
    #[case::gemini_chat_model_config_realtime_key("gemini_chat_model_config", json!({"native_audio": true}), false)]
    #[case::gemini_chat_model_config_embedding_key("gemini_chat_model_config", json!({"supports_multimodal": true}), false)]
    #[case::gemini_chat_model_config_image_output_price("gemini_chat_model_config", json!({"output_cost_per_image_token": 3e-5}), false)]
    #[case::openai_chat_model_config_image_price("openai_chat_model_config", json!({"input_cost_per_pixel": 1e-8}), false)]
    #[case::gemini_realtime_model_config("gemini_realtime_model_config", json!({"native_audio": true, "audio_only_live": false}), true)]
    #[case::gemini_realtime_model_config_empty("gemini_realtime_model_config", json!({}), true)]
    #[case::gemini_realtime_model_config_chat_key("gemini_realtime_model_config", json!({"supports_vision": true}), false)]
    #[case::gemini_realtime_model_config_price("gemini_realtime_model_config", json!({"input_cost_per_token": 1e-6}), false)]
    #[case::gemini_chat_model_config_empty("gemini_chat_model_config", json!({}), true)]
    #[case::gemini_chat_model_config_unknown_key("gemini_chat_model_config", json!({"uses_thinking": false}), false)]
    #[case::gemini_chat_model_config_not_a_flag("gemini_chat_model_config", json!({"uses_thinking_level": "yes"}), false)]
    #[case::gemini_chat_model_config_not_an_object("gemini_chat_model_config", json!(true), false)]
    #[case::gemini_provider_config("gemini_provider_config", json!({"uses_v1alpha_api": true}), true)]
    #[case::gemini_provider_config_model_key("gemini_provider_config", json!({"uses_thinking_level": true}), false)]
    #[case::vertex_ai_provider_config("vertex_ai_provider_config", json!({"audio_api": "lyria_predict"}), true)]
    #[case::gemini_chat_model_config_flat_named_key(
        "gemini_chat_model_config",
        json!({"supports_part_media_resolution": true, "supports_media_in_tool_response": false}),
        true
    )]
    #[case::gemini_chat_model_config_provider_key(
        "gemini_chat_model_config",
        json!({"supports_logprobs": false}),
        false
    )]
    #[case::gemini_provider_config_shared_key(
        "gemini_provider_config",
        json!({"supports_speech_metadata": false, "supports_url_context": true}),
        true
    )]
    #[case::gemini_provider_config_vertex_key(
        "gemini_provider_config",
        json!({"uses_embed_content": true}),
        false
    )]
    #[case::vertex_ai_provider_config_shared_key(
        "vertex_ai_provider_config",
        json!({"supports_speech_metadata": true, "supports_logprobs": true}),
        true
    )]
    #[case::vertex_ai_provider_config_speaker_labels_with_custom_vocabulary(
        "vertex_ai_provider_config",
        json!({"supports_speaker_labels_with_custom_vocabulary": true}),
        true
    )]
    #[case::vertex_ai_provider_config_audio_formats(
        "vertex_ai_provider_config",
        json!({"supported_audio_formats": ["mp3", "wav"], "uses_embed_content": true}),
        true
    )]
    #[case::vertex_ai_provider_config_unknown_audio_format(
        "vertex_ai_provider_config",
        json!({"supported_audio_formats": ["flac_x"]}),
        false
    )]
    #[case::gemini_chat_model_config_key_every_model_has(
        "gemini_chat_model_config",
        json!({"supports_vision": true}),
        false
    )]
    #[case::gemini_chat_model_config_tool_choice_is_provider(
        "gemini_chat_model_config",
        json!({"supports_tool_choice": true}),
        false
    )]
    #[case::gemini_provider_config_key_every_provider_has(
        "gemini_provider_config",
        json!({"supports_tool_choice": true}),
        false
    )]
    #[case::gemini_provider_config_model_capability(
        "gemini_provider_config",
        json!({"supports_vision": true}),
        false
    )]
    #[case::vertex_ai_provider_config_key_every_provider_has(
        "vertex_ai_provider_config",
        json!({"supports_assistant_prefill": false}),
        false
    )]
    #[case::gemini_chat_model_config_effort_every_model_has(
        "gemini_chat_model_config",
        json!({"default_reasoning_effort": "medium"}),
        false
    )]
    #[case::vertex_ai_provider_config_unknown_api("vertex_ai_provider_config", json!({"audio_api": "lyria"}), false)]
    #[case::vertex_ai_provider_config_gemini_key("vertex_ai_provider_config", json!({"uses_v1alpha_api": true}), false)]
    #[case::deprecation_source("deprecation_source", json!("https://developers.openai.com/api/docs/deprecations"), true)]
    #[case::deprecation_source_not_a_url_string("deprecation_source", json!(7), false)]
    #[case::thinking_on_by_default("thinking_on_by_default", json!(true), true)]
    #[case::thinking_on_by_default_not_a_flag("thinking_on_by_default", json!("yes"), false)]
    #[case::anthropic_computer_use_tool_type("anthropic_computer_use_tool_type", json!("computer_20251124"), true)]
    #[case::later_anthropic_computer_use_tool_type("anthropic_computer_use_tool_type", json!("computer_20260801"), true)]
    #[case::anthropic_computer_use_tool_type_not_text("anthropic_computer_use_tool_type", json!(20250124), false)]
    #[case::misspelled_anthropic_computer_use_tool_type("anthropic_computer_use_tool_type", json!("computer_2025124"), false)]
    #[case::empty_anthropic_computer_use_tool_type("anthropic_computer_use_tool_type", json!(""), false)]
    #[case::other_tool_as_anthropic_computer_use_tool_type("anthropic_computer_use_tool_type", json!("bash_20250124"), false)]
    #[case::reasoning_contexts("reasoning_contexts", json!(["reasoning", "non_reasoning"]), true)]
    #[case::reasoning_modes("reasoning_modes", json!(["none", "adaptive"]), true)]
    #[case::reasoning_context_not_a_list("reasoning_contexts", json!("reasoning"), false)]
    #[case::reasoning_mode_not_a_string("reasoning_modes", json!([1]), false)]
    #[case::framing("token_count_framing", json!(12), true)]
    #[case::framing_written_as_text("token_count_framing", json!("12"), false)]
    #[case::framing_written_as_whole_float("token_count_framing", json!(12.0), true)]
    #[case::fractional_tool_framing("token_count_tool_framing", json!(1.5), false)]
    #[case::tool_framing("token_count_tool_framing", json!(214), true)]
    #[case::tool_framing_written_as_text("token_count_tool_framing", json!("214"), false)]
    #[case::tool_framing_as_a_flag("token_count_tool_framing", json!(true), false)]
    #[case::negative_tool_framing("token_count_tool_framing", json!(-1), false)]
    #[case::responses_framing("token_count_responses_framing", json!(38), true)]
    #[case::responses_framing_as_a_flag("token_count_responses_framing", json!(false), false)]
    #[case::responses_tool_framing("token_count_responses_tool_framing", json!(267), true)]
    #[case::responses_tool_framing_written_as_text("token_count_responses_tool_framing", json!("267"), false)]
    #[case::user_turn_framing("token_count_user_turn_framing", json!(19), true)]
    #[case::negative_user_turn_framing("token_count_user_turn_framing", json!(-1), false)]
    #[case::tool_call_framing("token_count_tool_call_framing", json!(21), true)]
    #[case::tool_call_framing_written_as_text("token_count_tool_call_framing", json!("21"), false)]
    #[case::host_rendered_tool_framing("token_count_host_rendered_tool_framing", json!(236), true)]
    #[case::host_rendered_tool_framing_written_as_text("token_count_host_rendered_tool_framing", json!("236"), false)]
    #[case::thinking_framing("token_count_thinking_framing", json!(24), true)]
    #[case::thinking_framing_as_a_flag("token_count_thinking_framing", json!(true), false)]
    #[case::non_thinking_framing("token_count_non_thinking_framing", json!(23), true)]
    #[case::negative_non_thinking_framing("token_count_non_thinking_framing", json!(-3), false)]
    #[case::non_thinking_framing_written_as_text("token_count_non_thinking_framing", json!("23"), false)]
    #[case::count_thinking_on_by_default("token_count_thinking_on_by_default", json!(true), true)]
    #[case::count_thinking_on_by_default_not_a_flag("token_count_thinking_on_by_default", json!("yes"), false)]
    #[case::thinking_switches(
        "token_count_thinking_switches",
        json!([
            "reasoning_effort",
            "thinking",
            "reasoning.effort",
            "reasoning.enabled",
            "chat_template_kwargs.thinking",
            "chat_template_kwargs.enable_thinking",
        ]),
        true
    )]
    #[case::no_thinking_switches("token_count_thinking_switches", json!([]), true)]
    #[case::unknown_thinking_switch("token_count_thinking_switches", json!(["reasoning"]), false)]
    #[case::thinking_switches_not_a_list("token_count_thinking_switches", json!("reasoning_effort"), false)]
    #[case::responses_thinking_switches(
        "token_count_responses_thinking_switches",
        json!(["reasoning.effort", "reasoning.enabled"]),
        true
    )]
    #[case::unknown_responses_thinking_switch("token_count_responses_thinking_switches", json!(["enabled"]), false)]
    #[case::grok_4_1_tool_template("token_count_tool_template", json!("grok-4.1"), true)]
    #[case::tool_template("token_count_tool_template", json!("grok-4.3"), true)]
    #[case::unknown_tool_template("token_count_tool_template", json!("grok-9"), false)]
    #[case::host_tool_template("token_count_host_tool_template", json!("grok-4.3-mantle"), true)]
    #[case::host_tool_template_as_a_model_template("token_count_host_tool_template", json!("grok-4.3"), false)]
    fn each_attribute_reads_its_own_type(
        #[case] key: &str,
        #[case] value: Value,
        #[case] valid: bool,
    ) {
        assert_eq!(
            Attributes::default()
                .read(key, &value)
                .map(|read| read.is_ok()),
            Some(valid)
        );
    }

    #[rstest]
    #[case::reasoning_effort("reasoning_effort", TokenCountThinkingSwitch::ReasoningEffort)]
    #[case::thinking("thinking", TokenCountThinkingSwitch::Thinking)]
    #[case::reasoning_object_effort(
        "reasoning.effort",
        TokenCountThinkingSwitch::ReasoningObjectEffort
    )]
    #[case::reasoning_object_enabled(
        "reasoning.enabled",
        TokenCountThinkingSwitch::ReasoningObjectEnabled
    )]
    #[case::chat_template_thinking(
        "chat_template_kwargs.thinking",
        TokenCountThinkingSwitch::ChatTemplateThinking
    )]
    #[case::chat_template_enable_thinking(
        "chat_template_kwargs.enable_thinking",
        TokenCountThinkingSwitch::ChatTemplateEnableThinking
    )]
    #[case::chat_template_args_thinking(
        "chat_template_args.thinking",
        TokenCountThinkingSwitch::ChatTemplateArgsThinking
    )]
    #[case::chat_template_args_enable_thinking(
        "chat_template_args.enable_thinking",
        TokenCountThinkingSwitch::ChatTemplateArgsEnableThinking
    )]
    fn each_thinking_switch_reads_and_writes_its_field_name(
        #[case] name: &str,
        #[case] switch: TokenCountThinkingSwitch,
    ) {
        assert_eq!(
            serde_json::from_value::<TokenCountThinkingSwitch>(json!(name)).unwrap(),
            switch
        );
        assert_eq!(serde_json::to_value(switch).unwrap(), json!(name));
    }

    #[rstest]
    fn keys_that_are_not_attributes_are_left_to_the_caller() {
        assert!(
            Attributes::default()
                .read("input_cost_per_token", &json!(1))
                .is_none()
        );
    }

    #[rstest]
    fn reasoning_metadata_is_retained() {
        let mut attributes = Attributes::default();
        attributes
            .read("reasoning_contexts", &json!(["reasoning", "non_reasoning"]))
            .unwrap()
            .unwrap();
        attributes
            .read("reasoning_modes", &json!(["none", "adaptive"]))
            .unwrap()
            .unwrap();
        assert_eq!(
            attributes.reasoning_contexts.unwrap(),
            ["reasoning", "non_reasoning"]
        );
        assert_eq!(attributes.reasoning_modes.unwrap(), ["none", "adaptive"]);
    }
}
