use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

use litellm_cost::money::{Multiplier, UnitPrice};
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
    anthropic_model_config: AnthropicModelCostMapConfig,
    /// What depends on the Anthropic API serving the model.
    anthropic_provider_config: AnthropicProviderCostMapConfig,
    audio_transcription_config: String,
    bedrock_converse_reasoning_signer: String,
    bedrock_converse_supports_strict_tools: bool,
    bedrock_invoke_takes_openai_chat_body: bool,
    /// Highest reasoning effort the Bedrock output_config accepts for this model.
    bedrock_output_config_effort_ceiling: EffortLevel,
    /// What depends on Amazon Bedrock serving the model.
    bedrock_provider_config: BedrockProviderCostMapConfig,
    comment: String,
    /// Reasoning effort the provider applies when the request omits reasoning_effort. Gates whether a non-default temperature or the top_p/logprobs sampling params are accepted, which hold only when the effort resolves to 'none'.
    default_reasoning_effort: EffortLevel,
    /// Date the provider deprecates the model, YYYY-MM-DD.
    deprecation_date: IsoDate,
    /// What depends on Fireworks AI serving the model.
    fireworks_ai_provider_config: FireworksAiProviderCostMapConfig,
    gemini_audio_only_live: bool,
    /// What a Gemini model does on every API that serves it.
    gemini_model_config: GeminiModelCostMapConfig,
    gemini_native_audio: bool,
    /// What depends on Google AI Studio serving the model.
    gemini_provider_config: GeminiProviderCostMapConfig,
    gemini_requires_thought_signature: bool,
    gemini_supports_function_call_id: bool,
    gemini_supports_integer_enums: bool,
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
    /// Primary API surface / task type of the model.
    mode: Mode,
    /// What an OpenAI model does on every API that serves it.
    openai_model_config: OpenaiModelCostMapConfig,
    /// What depends on the OpenAI API serving the model.
    openai_provider_config: OpenaiProviderCostMapConfig,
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
    token_count_tool_framing: u64 as NumericCount,
    token_count_tool_template: TokenCountToolTemplate,
    /// Provider default tokens-per-minute limit.
    tpm: u64 as Count,
    use_openai_responses_path: bool,
    uses_embed_content: bool,
    vertex_ai_audio_api: VertexAiAudioApi,
    /// What depends on Vertex AI serving the model.
    vertex_ai_provider_config: VertexAiProviderCostMapConfig,
    /// Whether web search is billed per query or per prompt.
    web_search_billing_unit: WebSearchBillingUnit,
    /// USD cost per call of the GA web_search tool, keyed by search context size, where it differs from search_context_cost_per_query.
    web_search_tool_cost_per_query: SearchContextCostPerQuery,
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

/// Declares one provider's `<provider>_model_config` object: the keys every provider shares, then its own.
/// An unknown key is an error, which `#[serde(flatten)]` of a shared struct could not keep.
macro_rules! model_config {
    ($(#[$doc:meta])* $name:ident { $($field:ident: $ty:ty),* $(,)? }) => {
        $(#[$doc])*
        #[macro_rules_attribute::apply(crate::wire_type)]
        #[derive(Default)]
        #[allow(non_snake_case)]
        #[serde(deny_unknown_fields)]
        pub struct $name {
            #[serde(skip_serializing_if = "Option::is_none")]
            pub default_reasoning_effort: Option<EffortLevel>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub reasoning_effort_levels: Option<Vec<EffortLevel>>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub supports_audio_input: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub supports_audio_output: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub supports_computer_use: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub supports_function_calling: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub supports_low_reasoning_effort: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub supports_max_reasoning_effort: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub supports_minimal_reasoning_effort: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub supports_none_reasoning_effort: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub supports_parallel_function_calling: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub supports_pdf_input: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub supports_reasoning: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub supports_sampling_params: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub supports_system_messages: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub supports_video_input: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub supports_vision: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub supports_xhigh_reasoning_effort: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub cache_creation_input_token_cost: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub cache_creation_input_token_cost_above_100k_tokens: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub cache_creation_input_token_cost_above_200k_tokens: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub cache_creation_input_token_cost_above_272k_tokens: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub cache_creation_input_token_cost_above_272k_tokens_flex: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub cache_creation_input_token_cost_above_272k_tokens_priority: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub cache_creation_input_token_cost_batches: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub cache_creation_input_token_cost_flex: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub cache_creation_input_token_cost_priority: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub cache_read_input_audio_token_cost: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub cache_read_input_audio_token_cost_priority: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub cache_read_input_image_token_cost: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub cache_read_input_token_cost: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub cache_read_input_token_cost_above_100k_tokens: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub cache_read_input_token_cost_above_200k_tokens: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub cache_read_input_token_cost_above_200k_tokens_priority: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub cache_read_input_token_cost_above_272k_tokens: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub cache_read_input_token_cost_above_272k_tokens_flex: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub cache_read_input_token_cost_above_272k_tokens_priority: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub cache_read_input_token_cost_above_512k_tokens: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub cache_read_input_token_cost_batches: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub cache_read_input_token_cost_flex: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub cache_read_input_token_cost_priority: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub explicit_cache_read_input_token_cost: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub input_cost_per_audio_token: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub input_cost_per_audio_token_batches: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub input_cost_per_audio_token_priority: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub input_cost_per_character: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub input_cost_per_image: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub input_cost_per_image_token: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub input_cost_per_image_token_batches: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub input_cost_per_pixel: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub input_cost_per_query: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub input_cost_per_second: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub input_cost_per_token: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub input_cost_per_token_above_100k_tokens: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub input_cost_per_token_above_200k_tokens: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub input_cost_per_token_above_200k_tokens_batches: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub input_cost_per_token_above_200k_tokens_priority: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub input_cost_per_token_above_272k_tokens: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub input_cost_per_token_above_272k_tokens_flex: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub input_cost_per_token_above_272k_tokens_priority: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub input_cost_per_token_above_512k_tokens: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub input_cost_per_token_batches: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub input_cost_per_token_flex: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub input_cost_per_token_priority: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub input_cost_per_video_per_second: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub input_cost_per_video_token: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub ocr_cost_per_page: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub output_cost_per_audio_token: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub output_cost_per_image: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub output_cost_per_image_1K: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub output_cost_per_image_2K: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub output_cost_per_image_token: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub output_cost_per_pixel: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub output_cost_per_reasoning_token: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub output_cost_per_second: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub output_cost_per_second_1080p: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub output_cost_per_second_2k: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub output_cost_per_second_480p: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub output_cost_per_second_4k: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub output_cost_per_second_720p: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub output_cost_per_token: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub output_cost_per_token_above_100k_tokens: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub output_cost_per_token_above_200k_tokens: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub output_cost_per_token_above_200k_tokens_batches: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub output_cost_per_token_above_200k_tokens_priority: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub output_cost_per_token_above_272k_tokens: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub output_cost_per_token_above_272k_tokens_flex: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub output_cost_per_token_above_272k_tokens_priority: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub output_cost_per_token_above_512k_tokens: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub output_cost_per_token_batches: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub output_cost_per_token_flex: Option<UnitPrice>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub output_cost_per_token_priority: Option<UnitPrice>,
            $(
                #[serde(skip_serializing_if = "Option::is_none")]
                pub $field: Option<$ty>,
            )*
        }
    };
}

/// Declares one provider's `<provider>_provider_config` object: the keys every provider shares, then its own.
/// An unknown key is an error, which `#[serde(flatten)]` of a shared struct could not keep.
macro_rules! provider_config {
    ($(#[$doc:meta])* $name:ident { $($field:ident: $ty:ty),* $(,)? }) => {
        $(#[$doc])*
        #[macro_rules_attribute::apply(crate::wire_type)]
        #[derive(Default)]
        #[serde(deny_unknown_fields)]
        pub struct $name {
            #[serde(skip_serializing_if = "Option::is_none")]
            pub supports_assistant_prefill: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub supports_mid_conversation_system: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub supports_native_streaming: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub supports_native_structured_output: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub supports_prompt_cache_breakpoint: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub supports_prompt_caching: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub supports_response_schema: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub supports_tool_choice: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub supports_tool_search: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            pub supports_web_search: Option<bool>,
            $(
                #[serde(skip_serializing_if = "Option::is_none")]
                pub $field: Option<$ty>,
            )*
        }
    };
}

model_config! {
    /// A row's `gemini_model_config`. An absent key leaves that behavior to the row's flat field or the model name.
    GeminiModelCostMapConfig {
        audio_only_live: bool,
        native_audio: bool,
        requires_thought_signature: bool,
        supports_continuation: bool,
        supports_embedding_image_input: bool,
        supports_function_call_id: bool,
        supports_image_size: bool,
        supports_integer_enums: bool,
        supports_media_in_tool_response: bool,
        supports_multimodal: bool,
        supports_part_media_resolution: bool,
        supports_penalty_parameters: bool,
        supports_response_json_schema: bool,
        uses_thinking_level: bool,
    }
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
        supports_speech_metadata: bool,
        supports_url_context: bool,
        uses_embed_content: bool,
    }
}

model_config! {
    /// A row's `anthropic_model_config`. An absent key leaves that behavior to the row's flat field.
    AnthropicModelCostMapConfig {
        cache_creation_input_token_cost_above_1hr: UnitPrice,
        cache_creation_input_token_cost_above_1hr_above_100k_tokens: UnitPrice,
        cache_creation_input_token_cost_above_1hr_above_200k_tokens: UnitPrice,
        supports_adaptive_thinking: bool,
        supports_between_tools_thinking: bool,
        supports_forced_tool_use: bool,
        supports_legacy_thinking: bool,
        supports_output_config: bool,
        supports_per_turn_effort: bool,
        thinking_always_on: bool,
        thinking_on_by_default: bool,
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
        supports_converse_reasoning_effort_block: bool,
        supports_converse_tool_result_images: bool,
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

model_config! {
    /// A row's `openai_model_config`. An absent key leaves that behavior to the row's flat field.
    OpenaiModelCostMapConfig {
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
        reasoning_contexts: Vec<String>,
        reasoning_modes: Vec<String>,
    }
}

provider_config! {
    /// A row's `openai_provider_config`. An absent key leaves that behavior to the row's flat field.
    OpenaiProviderCostMapConfig {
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

    use super::{Dbu, IsoDate};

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
    #[case::reasoning_signer("bedrock_converse_reasoning_signer", json!("oai"), true)]
    #[case::reasoning_signer_not_a_name("bedrock_converse_reasoning_signer", json!(["oai"]), false)]
    #[case::invoke_chat_body("bedrock_invoke_takes_openai_chat_body", json!(true), true)]
    #[case::invoke_chat_body_not_a_flag("bedrock_invoke_takes_openai_chat_body", json!("yes"), false)]
    #[case::gemini_thinking_level("gemini_uses_thinking_level", json!(false), true)]
    #[case::gemini_thinking_level_not_a_flag("gemini_uses_thinking_level", json!("yes"), false)]
    #[case::anthropic_model_config("anthropic_model_config", json!({"supports_vision": true, "default_reasoning_effort": "medium", "thinking_always_on": false}), true)]
    #[case::anthropic_model_config_empty("anthropic_model_config", json!({}), true)]
    #[case::anthropic_model_config_provider_key("anthropic_model_config", json!({"supports_mid_conversation_system": true}), false)]
    #[case::anthropic_model_config_openai_key("anthropic_model_config", json!({"reasoning_modes": ["pro"]}), false)]
    #[case::anthropic_model_config_not_a_flag("anthropic_model_config", json!({"supports_output_config": "yes"}), false)]
    #[case::anthropic_model_config_unknown_effort("anthropic_model_config", json!({"default_reasoning_effort": "highest"}), false)]
    #[case::anthropic_model_config_not_an_object("anthropic_model_config", json!(true), false)]
    #[case::anthropic_provider_config("anthropic_provider_config", json!({"supports_compaction": true, "supports_mid_conversation_system": false, "supports_prompt_caching": true}), true)]
    #[case::anthropic_provider_config_empty("anthropic_provider_config", json!({}), true)]
    #[case::anthropic_provider_config_flat_name("anthropic_provider_config", json!({"supports_anthropic_compaction": true}), false)]
    #[case::anthropic_provider_config_model_key("anthropic_provider_config", json!({"supports_vision": true}), false)]
    #[case::bedrock_provider_config("bedrock_provider_config", json!({"converse_reasoning_signer": "oai", "output_config_effort_ceiling": "high", "supports_tool_cache_point": true, "supports_tool_choice": true, "token_count_model": {"model": "claude-x"}, "token_count_tokenizer": "kimi_k3", "use_openai_responses_path": true}), true)]
    #[case::bedrock_provider_config_empty("bedrock_provider_config", json!({}), true)]
    #[case::bedrock_provider_config_unknown_effort("bedrock_provider_config", json!({"output_config_effort_ceiling": "highest"}), false)]
    #[case::bedrock_provider_config_unknown_tokenizer("bedrock_provider_config", json!({"token_count_tokenizer": "other"}), false)]
    #[case::bedrock_provider_config_count_model_without_a_model("bedrock_provider_config", json!({"token_count_model": {"region": "us-east-1"}}), false)]
    #[case::bedrock_provider_config_flat_name("bedrock_provider_config", json!({"supports_bedrock_tool_cache_point": true}), false)]
    #[case::bedrock_provider_config_model_key("bedrock_provider_config", json!({"supports_vision": true}), false)]
    #[case::bedrock_provider_config_not_an_object("bedrock_provider_config", json!("converse"), false)]
    #[case::fireworks_ai_provider_config("fireworks_ai_provider_config", json!({"supports_mid_conversation_system": false, "supports_tool_choice": true}), true)]
    #[case::fireworks_ai_provider_config_empty("fireworks_ai_provider_config", json!({}), true)]
    #[case::fireworks_ai_provider_config_not_a_flag("fireworks_ai_provider_config", json!({"supports_mid_conversation_system": 0}), false)]
    #[case::fireworks_ai_provider_config_other_key("fireworks_ai_provider_config", json!({"supports_fast_mode": true}), false)]
    #[case::openai_model_config("openai_model_config", json!({"supports_vision": true, "reasoning_effort_levels": ["low", "high"], "reasoning_modes": ["standard", "pro"]}), true)]
    #[case::openai_model_config_empty("openai_model_config", json!({}), true)]
    #[case::openai_model_config_provider_key("openai_model_config", json!({"supports_prompt_cache_breakpoint": true}), false)]
    #[case::openai_model_config_anthropic_key("openai_model_config", json!({"thinking_always_on": true}), false)]
    #[case::openai_model_config_mode_not_a_list("openai_model_config", json!({"reasoning_modes": "pro"}), false)]
    #[case::openai_model_config_unknown_effort_level("openai_model_config", json!({"reasoning_effort_levels": ["highest"]}), false)]
    #[case::openai_provider_config("openai_provider_config", json!({"supports_native_streaming": false, "supports_tool_search": true}), true)]
    #[case::openai_provider_config_empty("openai_provider_config", json!({}), true)]
    #[case::openai_provider_config_not_a_flag("openai_provider_config", json!({"supports_web_search": 1}), false)]
    #[case::anthropic_model_config_prices("anthropic_model_config", json!({"input_cost_per_token": 3e-6, "cache_creation_input_token_cost_above_1hr": 6e-6}), true)]
    #[case::anthropic_model_config_price_written_as_whole_number("anthropic_model_config", json!({"input_cost_per_token": 0}), true)]
    #[case::anthropic_model_config_negative_price("anthropic_model_config", json!({"input_cost_per_token": -1e-6}), false)]
    #[case::anthropic_model_config_openai_price("anthropic_model_config", json!({"cache_creation_input_token_cost_above_12hr": 6e-6}), false)]
    #[case::openai_model_config_prices("openai_model_config", json!({"output_cost_per_token_priority": 2e-5, "cache_creation_input_token_cost_above_12hr": 4e-6}), true)]
    #[case::openai_model_config_anthropic_price("openai_model_config", json!({"cache_creation_input_token_cost_above_1hr": 6e-6}), false)]
    #[case::gemini_model_config_prices("gemini_model_config", json!({"input_cost_per_token_above_200k_tokens": 4e-6, "output_cost_per_image_1K": 0.04}), true)]
    #[case::gemini_model_config_provider_price("gemini_model_config", json!({"cache_read_input_token_cost_above_200k_tokens_flex": 1e-7}), false)]
    #[case::openai_provider_config_prices("openai_provider_config", json!({"fedramp_uplift_multiplier": 1.1, "input_cost_per_token_decisions": 1e-6}), true)]
    #[case::openai_provider_config_multiplier_below_one("openai_provider_config", json!({"fedramp_uplift_multiplier": 0.9}), false)]
    #[case::openai_provider_config_model_price("openai_provider_config", json!({"input_cost_per_token": 1e-6}), false)]
    #[case::vertex_ai_provider_config_prices("vertex_ai_provider_config", json!({"regional_endpoint_uplift_multiplier": 1.1}), true)]
    #[case::bedrock_provider_config_prices("bedrock_provider_config", json!({"cost_per_second": 0.001, "guardrail_cost_per_unit": {"contentPolicyUnits": 0.00015}}), true)]
    #[case::bedrock_provider_config_guardrail_price_not_a_table("bedrock_provider_config", json!({"guardrail_cost_per_unit": 0.00015}), false)]
    #[case::openai_provider_config_bedrock_key("openai_provider_config", json!({"use_openai_responses_path": true}), false)]
    #[case::gemini_model_config("gemini_model_config", json!({"native_audio": true, "uses_thinking_level": false}), true)]
    #[case::gemini_model_config_empty("gemini_model_config", json!({}), true)]
    #[case::gemini_model_config_unknown_key("gemini_model_config", json!({"uses_thinking": false}), false)]
    #[case::gemini_model_config_not_a_flag("gemini_model_config", json!({"uses_thinking_level": "yes"}), false)]
    #[case::gemini_model_config_not_an_object("gemini_model_config", json!(true), false)]
    #[case::gemini_provider_config("gemini_provider_config", json!({"uses_v1alpha_api": true}), true)]
    #[case::gemini_provider_config_model_key("gemini_provider_config", json!({"uses_thinking_level": true}), false)]
    #[case::vertex_ai_provider_config("vertex_ai_provider_config", json!({"audio_api": "lyria_predict"}), true)]
    #[case::gemini_model_config_flat_named_key(
        "gemini_model_config",
        json!({"supports_part_media_resolution": true, "supports_sampling_params": false}),
        true
    )]
    #[case::gemini_model_config_provider_key(
        "gemini_model_config",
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
        json!({"supports_speech_metadata": true, "supports_mid_conversation_system": true}),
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
    #[case::gemini_model_config_effort_levels(
        "gemini_model_config",
        json!({"reasoning_effort_levels": ["low", "high"], "supports_vision": true}),
        true
    )]
    #[case::gemini_model_config_unknown_effort_level(
        "gemini_model_config",
        json!({"reasoning_effort_levels": ["extreme_x"]}),
        false
    )]
    #[case::gemini_model_config_tool_choice_is_provider(
        "gemini_model_config",
        json!({"supports_tool_choice": true}),
        false
    )]
    #[case::gemini_provider_config_tool_choice(
        "gemini_provider_config",
        json!({"supports_tool_choice": true, "supports_prompt_caching": false}),
        true
    )]
    #[case::gemini_provider_config_model_capability(
        "gemini_provider_config",
        json!({"supports_vision": true}),
        false
    )]
    #[case::vertex_ai_provider_config_assistant_prefill(
        "vertex_ai_provider_config",
        json!({"supports_assistant_prefill": false, "supports_tool_choice": true}),
        true
    )]
    #[case::gemini_model_config_default_effort(
        "gemini_model_config",
        json!({"default_reasoning_effort": "medium", "supports_low_reasoning_effort": true}),
        true
    )]
    #[case::gemini_provider_config_base_key(
        "gemini_provider_config",
        json!({"supports_tool_search": false, "supports_mid_conversation_system": false}),
        true
    )]
    #[case::vertex_ai_provider_config_unknown_api("vertex_ai_provider_config", json!({"audio_api": "lyria"}), false)]
    #[case::vertex_ai_provider_config_gemini_key("vertex_ai_provider_config", json!({"uses_v1alpha_api": true}), false)]
    #[case::deprecation_source("deprecation_source", json!("https://developers.openai.com/api/docs/deprecations"), true)]
    #[case::deprecation_source_not_a_url_string("deprecation_source", json!(7), false)]
    #[case::thinking_on_by_default("thinking_on_by_default", json!(true), true)]
    #[case::thinking_on_by_default_not_a_flag("thinking_on_by_default", json!("yes"), false)]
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
