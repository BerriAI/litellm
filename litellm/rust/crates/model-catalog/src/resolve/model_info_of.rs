//! The catalog-only `get_model_info` lookup over a host's table: `get_model_info_helper(catalog_only=True)` and
//! `_look_up_model_info` in `litellm/utils.py`, which a registration lands with and a deployment's payload inherits
//! rates from

use indexmap::IndexMap;
use serde_json::Value;

use super::{Candidates, provider_matches};
use crate::FieldValue;

/// `_BACKFILL_MODES`
const BACKFILL_MODES: [&str; 2] = ["chat", "responses"];
/// `PROVIDERS_THAT_AUTHENTICATE_ON_PROVIDER_INFO`, whose `get_llm_provider` runs an OAuth device flow
pub(crate) const AUTHENTICATING_PROVIDERS: [&str; 2] = ["github_copilot", "chatgpt"];
const MODE: &str = "mode";
const PROVIDER: &str = "litellm_provider";

/// The fields `ModelInfoBase(...)` in `_look_up_model_info` builds, in its order
const MODEL_INFO_BASE_FIELDS: [&str; 215] = [
    "key",
    "max_tokens",
    "max_input_tokens",
    "max_output_tokens",
    "input_cost_per_token",
    "input_cost_per_token_flex",
    "input_cost_per_token_priority",
    "input_cost_per_token_balanced",
    "input_cost_per_token_ultrafast",
    "cache_creation_input_token_cost",
    "cache_creation_input_token_cost_above_200k_tokens",
    "cache_creation_input_token_cost_above_272k_tokens",
    "cache_creation_input_token_cost_above_272k_tokens_priority",
    "cache_creation_input_token_cost_above_272k_tokens_flex",
    "cache_creation_input_token_cost_above_272k_tokens_ultrafast",
    "cache_creation_input_token_cost_flex",
    "cache_creation_input_token_cost_priority",
    "cache_creation_input_token_cost_ultrafast",
    "cache_read_input_token_cost",
    "cache_read_input_audio_token_cost",
    "cache_read_input_audio_token_cost_flex",
    "cache_read_input_audio_token_cost_priority",
    "cache_read_input_audio_token_cost_batches",
    "cache_read_input_image_token_cost_batches",
    "explicit_cache_read_input_token_cost",
    "cache_read_input_image_token_cost",
    "cache_read_input_image_token_cost_priority",
    "prompt_cache_min_tokens",
    "cache_read_input_token_cost_above_200k_tokens",
    "cache_read_input_token_cost_above_200k_tokens_priority",
    "cache_read_input_token_cost_above_272k_tokens",
    "cache_read_input_token_cost_above_272k_tokens_priority",
    "cache_read_input_token_cost_above_272k_tokens_flex",
    "cache_read_input_token_cost_above_272k_tokens_ultrafast",
    "cache_read_input_token_cost_above_512k_tokens",
    "cache_read_input_token_cost_flex",
    "cache_read_input_token_cost_priority",
    "cache_read_input_token_cost_balanced",
    "cache_read_input_token_cost_ultrafast",
    "cache_read_input_token_cost_batches",
    "cache_read_input_token_cost_above_200k_tokens_batches",
    "cache_read_input_token_cost_above_272k_tokens_batches",
    "cache_creation_input_token_cost_batches",
    "cache_creation_input_token_cost_above_200k_tokens_batches",
    "cache_creation_input_token_cost_above_272k_tokens_batches",
    "cache_creation_input_token_cost_above_1hr",
    "cache_creation_input_token_cost_above_12hr",
    "cache_creation_input_token_cost_above_12hr_flex",
    "cache_creation_input_token_cost_above_12hr_priority",
    "cache_creation_input_token_cost_above_12hr_above_272k_tokens",
    "cache_creation_input_token_cost_above_12hr_above_272k_tokens_flex",
    "cache_creation_input_token_cost_above_12hr_above_272k_tokens_priority",
    "cache_creation_input_token_cost_above_12hr_batches",
    "cache_creation_input_token_cost_above_12hr_ultrafast",
    "cache_creation_input_token_cost_above_12hr_above_272k_tokens_batches",
    "cache_creation_input_token_cost_above_12hr_above_272k_tokens_ultrafast",
    "off_peak_pricing",
    "input_cost_per_character",
    "input_cost_per_token_above_128k_tokens",
    "input_cost_per_token_above_200k_tokens",
    "input_cost_per_token_above_200k_tokens_priority",
    "input_cost_per_token_above_272k_tokens",
    "input_cost_per_token_above_272k_tokens_priority",
    "input_cost_per_token_above_272k_tokens_flex",
    "input_cost_per_token_above_272k_tokens_ultrafast",
    "input_cost_per_token_above_512k_tokens",
    "input_cost_per_query",
    "cost_per_second",
    "input_cost_per_second",
    "input_cost_per_text_message",
    "input_cost_per_audio_token",
    "input_cost_per_audio_token_flex",
    "input_cost_per_audio_token_above_200k_tokens",
    "input_cost_per_audio_token_above_200k_tokens_flex",
    "input_cost_per_audio_token_above_200k_tokens_priority",
    "input_cost_per_audio_token_above_200k_tokens_batches",
    "input_cost_per_audio_token_priority",
    "input_cost_per_image_token",
    "input_cost_per_image_token_priority",
    "input_cost_per_video_token",
    "input_cost_per_audio_token_batches",
    "input_cost_per_image_token_batches",
    "input_cost_per_image",
    "input_cost_per_audio_per_second",
    "input_cost_per_video_per_second",
    "input_cost_per_token_batches",
    "input_cost_per_video_token_batches",
    "input_cost_per_token_above_200k_tokens_batches",
    "input_cost_per_token_above_200k_tokens_flex",
    "input_cost_per_token_above_272k_tokens_batches",
    "output_cost_per_token_batches",
    "output_cost_per_token_above_200k_tokens_batches",
    "output_cost_per_token_above_200k_tokens_flex",
    "output_cost_per_token_above_272k_tokens_batches",
    "output_cost_per_token",
    "output_cost_per_token_flex",
    "output_cost_per_token_priority",
    "output_cost_per_token_balanced",
    "output_cost_per_token_ultrafast",
    "regional_processing_uplift_multiplier_eu",
    "regional_processing_uplift_multiplier_us",
    "fedramp_uplift_multiplier",
    "regional_endpoint_uplift_multiplier",
    "output_cost_per_audio_token",
    "output_cost_per_character",
    "output_cost_per_reasoning_token",
    "output_cost_per_reasoning_token_flex",
    "output_cost_per_reasoning_token_priority",
    "output_cost_per_token_above_128k_tokens",
    "output_cost_per_character_above_128k_tokens",
    "output_cost_per_token_above_200k_tokens",
    "output_cost_per_token_above_200k_tokens_priority",
    "output_cost_per_token_above_272k_tokens",
    "output_cost_per_token_above_272k_tokens_priority",
    "output_cost_per_token_above_272k_tokens_flex",
    "output_cost_per_token_above_272k_tokens_ultrafast",
    "output_cost_per_token_above_512k_tokens",
    "output_cost_per_second",
    "output_cost_per_second_1080p",
    "output_cost_per_video_clip",
    "output_cost_per_second_480p",
    "output_cost_per_second_720p",
    "output_cost_per_second_768p",
    "output_cost_per_second_2k",
    "output_cost_per_second_4k",
    "output_cost_per_video",
    "output_cost_per_video_per_second",
    "output_cost_per_image",
    "output_cost_per_image_1K",
    "output_cost_per_image_2K",
    "output_cost_per_billable_unit",
    "output_cost_per_pixel",
    "output_cost_per_image_token",
    "output_cost_per_image_token_batches",
    "output_cost_per_image_token_priority",
    "output_cost_per_image_token_flex",
    "output_cost_per_video_token",
    "output_vector_size",
    "citation_cost_per_token",
    "tiered_pricing",
    "litellm_provider",
    "mode",
    "supported_endpoints",
    "supports_system_messages",
    "supports_response_schema",
    "supports_vision",
    "supports_function_calling",
    "supports_parallel_function_calling",
    "supports_tool_choice",
    "supports_assistant_prefill",
    "supports_prompt_caching",
    "supports_prompt_cache_breakpoint",
    "supports_openai_prompt_cache_breakpoint",
    "supports_bedrock_converse_cache_point",
    "supports_thinking_cache_preservation",
    "supports_audio_input",
    "supports_video_input",
    "supports_box_questions",
    "supports_audio_output",
    "supports_pdf_input",
    "supports_embedding_image_input",
    "supports_native_streaming",
    "supports_native_structured_output",
    "supports_bedrock_native_structured_output",
    "supports_bedrock_native_structured_output_by_default",
    "supports_web_search",
    "supports_url_context",
    "supports_continuation",
    "supports_reasoning",
    "supports_adaptive_thinking",
    "supports_legacy_thinking",
    "thinking_always_on",
    "thinking_on_by_default",
    "supports_tool_search",
    "supports_per_turn_control",
    "supports_server_side_fallback",
    "supports_mid_conversation_system",
    "supports_anthropic_thinking_payload",
    "supports_anthropic_compaction",
    "supports_none_reasoning_effort",
    "supports_minimal_reasoning_effort",
    "supports_low_reasoning_effort",
    "supports_xhigh_reasoning_effort",
    "supports_max_reasoning_effort",
    "reasoning_effort_levels",
    "reasoning_modes",
    "reasoning_contexts",
    "default_reasoning_effort",
    "bedrock_output_config_effort_ceiling",
    "bedrock_converse_supports_strict_tools",
    "supports_regex_lookaround",
    "supports_computer_use",
    "search_context_cost_per_query",
    "search_queries_cost_per_query",
    "web_search_billing_unit",
    "search_free_requests",
    "google_maps_grounding_cost_per_query",
    "tpm",
    "rpm",
    "ocr_cost_per_page",
    "ocr_cost_per_page_batches",
    "ocr_cost_per_credit",
    "annotation_cost_per_page",
    "annotation_cost_per_page_batches",
    "provider_specific_entry",
    "uses_embed_content",
    "supports_image_size",
    "supported_audio_formats",
    "token_count_framing",
    "token_count_tool_framing",
    "token_count_responses_framing",
    "token_count_responses_tool_framing",
    "token_count_model",
    "token_count_tokenizer",
    "vertex_ai_audio_api",
];

/// A host's value in a row, read the way Python reads it where the lookup branches on it
pub trait HostValue: FieldValue {
    /// Python's `bool(value)`
    fn truthy(&self) -> bool;
    fn is_none(&self) -> bool;
    /// The value when it is a `bool`
    fn as_bool(&self) -> Option<bool>;
    /// The value read as `Mapping[str, object]`, `None` when it is not one
    fn as_map(&self) -> Option<IndexMap<String, Self>>;
    /// The value read as a sequence of `Mapping[str, object]`, `None` when it is not one
    fn as_maps(&self) -> Option<Vec<IndexMap<String, Self>>>;
}

impl HostValue for Value {
    fn truthy(&self) -> bool {
        match self {
            Value::Null => false,
            Value::Bool(flag) => *flag,
            Value::Number(number) => number.as_f64().is_some_and(|number| number != 0.0),
            Value::String(text) => !text.is_empty(),
            Value::Array(items) => !items.is_empty(),
            Value::Object(fields) => !fields.is_empty(),
        }
    }

    fn is_none(&self) -> bool {
        self.is_null()
    }

    fn as_bool(&self) -> Option<bool> {
        self.as_bool()
    }

    fn as_map(&self) -> Option<IndexMap<String, Self>> {
        self.as_object().map(|fields| {
            fields
                .iter()
                .map(|(field, value)| (field.clone(), value.clone()))
                .collect()
        })
    }

    fn as_maps(&self) -> Option<Vec<IndexMap<String, Self>>> {
        self.as_array()?.iter().map(HostValue::as_map).collect()
    }
}

/// `get_llm_provider(model)` for a model named without a provider
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InferredProvider {
    pub split_model: String,
    pub provider: String,
}

/// A key the lookup refuses to register, which the host raises
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Refusal {
    #[error("{model} names only a Bedrock cross-region prefix, not a model")]
    RegionOnlyBedrockModel { model: String },
}

/// What the lookup reads from the host's table, and the host values it builds
pub trait CatalogSource<V> {
    type Error;
    /// `get_model_cost_key`: `name` when the table has it, else the key that differs from it only in case
    fn find_key(&self, name: &str) -> Result<Option<String>, Self::Error>;
    /// The row under exactly `key`
    fn row(&self, key: &str) -> Result<Option<IndexMap<String, V>>, Self::Error>;
    /// `match_capability_generalizations(name)`
    fn capability_fields(&self, name: &str) -> Result<Option<IndexMap<String, V>>, Self::Error>;
    /// `match_fill_missing_generalizations(key, provider)`
    fn filling_fields(&self, key: &str, provider: &str)
    -> Result<IndexMap<String, V>, Self::Error>;
    /// `name in LlmProvidersSet`
    fn is_provider(&self, name: &str) -> Result<bool, Self::Error>;
    /// The provider's own cost key for `model` (`get_model_cost_key` on its model info), when it has one
    fn provider_cost_key(&self, model: &str, provider: &str)
    -> Result<Option<String>, Self::Error>;
    /// `get_llm_provider(model)`, `None` when it raises
    fn inferred_provider(&self, model: &str) -> Result<Option<InferredProvider>, Self::Error>;
    /// The name the lookup reads `model` as before it starts: the Azure deployment names, and the Vertex `meta/`
    /// and `@latest` spellings when `provider` is `vertex_ai`. `None` when it keeps `model`
    fn renamed_model(
        &self,
        model: &str,
        provider: Option<&str>,
    ) -> Result<Option<String>, Self::Error>;
    /// Python's `str(value)`
    fn text_of(&self, value: &V) -> Result<String, Self::Error>;
    /// The host's error for a key the lookup refuses
    fn refused(&self, refusal: Refusal) -> Self::Error;
    fn new_none(&self) -> V;
    fn new_text(&self, text: &str) -> V;
    fn new_bool(&self, flag: bool) -> V;
    fn new_int(&self, number: i64) -> V;
    fn new_map(&self, fields: IndexMap<String, V>) -> V;
    fn new_list(&self, items: Vec<V>) -> V;
}

/// One model as the catalog lookup returns it: the key it matched and the `ModelInfoBase` fields built from that row,
/// with `input_cost_per_token` and `output_cost_per_token` set to `0` where the row has none
#[derive(Clone, Debug, PartialEq)]
pub struct CatalogModelInfo<V> {
    pub key: String,
    pub fields: IndexMap<String, V>,
}

/// What `get_model_info_helper(model, provider, catalog_only=True)` finds
#[derive(Clone, Debug, PartialEq)]
pub enum ModelInfoOf<V> {
    /// A row under one of the seven names whose provider matches
    Row(CatalogModelInfo<V>),
    /// No name is a key and a capability rule matches, which carries no prices
    Generalized(CatalogModelInfo<V>),
    /// `ModelNotMappedError`
    Unmapped,
}

/// The catalog-only `get_model_info` lookup of `model` through `custom_llm_provider`
pub fn model_info_of<V: HostValue, S: CatalogSource<V>>(
    model: &str,
    custom_llm_provider: Option<&str>,
    source: &S,
) -> Result<ModelInfoOf<V>, S::Error> {
    let provider = custom_llm_provider.map(|provider| match provider {
        "vertex_ai_beta" => "vertex_ai",
        provider => provider,
    });
    let renamed = source.renamed_model(model, provider)?;
    let model = renamed.as_deref().unwrap_or(model);
    let (names, provider) = potential_names(
        model,
        provider.or_else(|| authenticating_provider(model)),
        source,
    )?;
    let order: Vec<&str> = names.in_lookup_order().collect();
    if let Some((key, row)) = first_registered_match(&order, provider.as_deref(), source)? {
        let row = with_missing_filled(&key, row, source)?;
        return Ok(ModelInfoOf::Row(built(
            key,
            &row,
            provider.as_deref(),
            source,
        )?));
    }
    let Some((key, row)) = generalization(&order, provider.as_deref(), source)? else {
        return Ok(ModelInfoOf::Unmapped);
    };
    Ok(ModelInfoOf::Generalized(built(
        key,
        &row,
        provider.as_deref(),
        source,
    )?))
}

/// `declared_authenticating_provider(model)`: the provider prefix of a model one of them authenticates
pub(crate) fn authenticating_provider(model: &str) -> Option<&str> {
    let (prefix, _) = model.split_once('/')?;
    AUTHENTICATING_PROVIDERS.contains(&prefix).then_some(prefix)
}

/// A key and its row
type Found<V> = (String, IndexMap<String, V>);

/// `get_potential_model_names`, with the provider it read the names through
fn potential_names<V, S: CatalogSource<V>>(
    model: &str,
    provider: Option<&str>,
    source: &S,
) -> Result<(Candidates, Option<String>), S::Error> {
    let (names, provider) = match provider {
        Some(provider) => (
            Candidates::potential(model, provider),
            Some(provider.to_owned()),
        ),
        None => {
            let inferred = source.inferred_provider(model)?;
            let names = Candidates::unprefixed(
                model,
                inferred
                    .as_ref()
                    .map(|inferred| (inferred.split_model.as_str(), inferred.provider.as_str())),
            );
            (names, inferred.map(|inferred| inferred.provider))
        }
    };
    let Some(provider_name) = provider.as_deref().filter(|_| names.split_model.is_some()) else {
        return Ok((names, provider));
    };
    let cost_key = match source.is_provider(provider_name)? {
        true => source.provider_cost_key(
            names.split_model.as_deref().unwrap_or_default(),
            provider_name,
        )?,
        false => None,
    };
    let names = match cost_key.filter(|key| !key.is_empty()) {
        Some(key) => Candidates {
            provider_prefixed_model_name: Some(key),
            ..names
        },
        None => names,
    };
    Ok((names, provider))
}

/// `_first_registered_match`: the first name that is a key whose row's provider matches
fn first_registered_match<V: HostValue, S: CatalogSource<V>>(
    order: &[&str],
    provider: Option<&str>,
    source: &S,
) -> Result<Option<Found<V>>, S::Error> {
    for name in order {
        let Some(key) = source.find_key(name)? else {
            continue;
        };
        let Some(row) = source.row(&key)? else {
            continue;
        };
        let entry_provider = row.get(PROVIDER).and_then(FieldValue::text);
        if provider_matches(entry_provider.as_deref(), provider.unwrap_or_default()) {
            return Ok(Some((key, row)));
        }
    }
    Ok(None)
}

/// `mapped_model_fill_missing`: the capability rules flagged for the row's provider fill the keys the row leaves out,
/// for a row whose mode backfills
fn with_missing_filled<V: HostValue, S: CatalogSource<V>>(
    key: &str,
    row: IndexMap<String, V>,
    source: &S,
) -> Result<IndexMap<String, V>, S::Error> {
    let mode = match row.get(MODE) {
        Some(mode) => mode.text(),
        None => Some("chat".to_owned()),
    };
    let provider = match row.get(PROVIDER) {
        Some(provider) => provider.text(),
        None => Some(String::new()),
    };
    let (Some(mode), Some(provider)) = (mode, provider) else {
        return Ok(row);
    };
    if !BACKFILL_MODES.contains(&mode.as_str()) {
        return Ok(row);
    }
    let missing: Vec<(String, V)> = source
        .filling_fields(key, &provider)?
        .into_iter()
        .filter(|(field, _)| !row.contains_key(field))
        .collect();
    Ok(missing.into_iter().chain(row).collect())
}

/// `_get_model_info_from_generalization`: rules lose to any name that is a key, whatever its provider
fn generalization<V: HostValue, S: CatalogSource<V>>(
    order: &[&str],
    provider: Option<&str>,
    source: &S,
) -> Result<Option<Found<V>>, S::Error> {
    for name in order {
        if source.find_key(name)?.is_some() {
            return Ok(None);
        }
    }
    for name in order {
        let Some(fields) = source.capability_fields(name)? else {
            continue;
        };
        let fields = match provider {
            Some(provider) => {
                let mut fields = fields;
                fields.insert(PROVIDER.to_owned(), source.new_text(provider));
                fields
            }
            None => fields,
        };
        return Ok(Some(((*name).to_owned(), fields)));
    }
    Ok(None)
}

/// The `ModelInfoBase(...)` `_look_up_model_info` returns for the row it found under `key`
fn built<V: HostValue, S: CatalogSource<V>>(
    key: String,
    row: &IndexMap<String, V>,
    provider: Option<&str>,
    source: &S,
) -> Result<CatalogModelInfo<V>, S::Error> {
    let get = |field: &str| row.get(field).cloned().unwrap_or_else(|| source.new_none());
    let set = |field: &str| row.get(field).filter(|value| !value.is_none()).cloned();
    let fields: IndexMap<String, V> = MODEL_INFO_BASE_FIELDS
        .into_iter()
        .map(|field| {
            let value = match field {
                "key" => source.new_text(&key),
                "max_tokens" => match row.get("max_output_tokens").filter(|value| value.truthy()) {
                    Some(output) => output.clone(),
                    None => get("max_input_tokens"),
                },
                "input_cost_per_token" | "output_cost_per_token" => {
                    set(field).unwrap_or_else(|| source.new_int(0))
                }
                PROVIDER => match (row.get(PROVIDER), provider) {
                    (Some(declared), _) => declared.clone(),
                    (None, Some(provider)) => source.new_text(provider),
                    (None, None) => source.new_none(),
                },
                "supports_native_structured_output" => {
                    native_structured_output_support(row, source)
                }
                field => get(field),
            };
            (field.to_owned(), value)
        })
        .collect();
    let above_threshold: Vec<(String, V)> = row
        .iter()
        .filter(|(field, _)| !fields.contains_key(field.as_str()) && is_above_threshold_cost(field))
        .map(|(field, value)| (field.clone(), value.clone()))
        .collect();
    Ok(CatalogModelInfo {
        key,
        fields: fields.into_iter().chain(above_threshold).collect(),
    })
}

/// `native_structured_output_support`
fn native_structured_output_support<V: HostValue, S: CatalogSource<V>>(
    row: &IndexMap<String, V>,
    source: &S,
) -> V {
    if row
        .get("supports_bedrock_native_structured_output_by_default")
        .is_some_and(HostValue::truthy)
    {
        let disabled = row
            .get("supports_bedrock_native_structured_output")
            .and_then(HostValue::as_bool)
            == Some(false);
        return source.new_bool(!disabled);
    }
    match row.get("supports_native_structured_output") {
        Some(declared) if declared.as_bool().is_some() => declared.clone(),
        _ => source.new_none(),
    }
}

/// `ABOVE_THRESHOLD_COST_KEY_PATTERN`, `_above_\d+k?_tokens(?:_batches)?$`
fn is_above_threshold_cost(field: &str) -> bool {
    let Some(threshold) = field
        .strip_suffix("_tokens_batches")
        .or_else(|| field.strip_suffix("_tokens"))
    else {
        return false;
    };
    let threshold = threshold.strip_suffix('k').unwrap_or(threshold);
    let digits = threshold.len()
        - threshold
            .trim_end_matches(|c: char| c.is_ascii_digit())
            .len();
    digits > 0 && threshold[..threshold.len() - digits].ends_with("_above_")
}
