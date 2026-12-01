//! `ModelInfoBase` as `_look_up_model_info` in `litellm/utils.py` builds it from the row the catalog lookup found

use indexmap::IndexMap;

use crate::{HostValue, ModelInfoOf};

/// The fields of `ModelInfoBase(...)`, in the order Python builds them. Python's `ModelInfoBase` declares a few more,
/// which its build never copies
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

/// How a field of `ModelInfoBase` is read from the row. Every field not named here is copied as the row has it
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Slot {
    Copied,
    /// The matched key
    Key,
    /// `max_output_tokens` when truthy, else `max_input_tokens`
    MaxTokens,
    /// `input_cost_per_token` and `output_cost_per_token`, which `UnsetPrice` reads when the row leaves them unset
    TokenPrice,
    /// The row's own, else the provider the lookup read through. A capability rule takes the lookup's provider
    Provider,
    /// `native_structured_output_support`
    NativeStructuredOutput,
}

impl Slot {
    fn of(field: &str) -> Self {
        match field {
            "key" => Self::Key,
            "max_tokens" => Self::MaxTokens,
            "input_cost_per_token" | "output_cost_per_token" => Self::TokenPrice,
            "litellm_provider" => Self::Provider,
            "supports_native_structured_output" => Self::NativeStructuredOutput,
            _ => Self::Copied,
        }
    }
}

/// What a token price the row leaves unset reads as: `0`, or `None` for `preserve_unset_costs=True`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnsetPrice {
    Zero,
    None,
}

/// The values the host makes for a field the row does not hold as is
pub trait NewValue<V> {
    fn none(&self) -> V;
    fn text(&self, text: &str) -> V;
    fn int(&self, number: i64) -> V;
    fn bool(&self, flag: bool) -> V;
}

/// The `ModelInfoBase` fields of what the lookup found, from `row`, its fields as `filled_fields` reads them. `None`
/// for a model it did not map. A row field outside `ModelInfoBase` is kept when it names a price above a token
/// threshold
pub fn model_info_base<V: HostValue, R>(
    found: &ModelInfoOf<R>,
    row: &IndexMap<String, V>,
    unset: UnsetPrice,
    values: &impl NewValue<V>,
) -> Option<IndexMap<String, V>> {
    let (found, rule) = match found {
        ModelInfoOf::Row(found) => (found, false),
        ModelInfoOf::Rule(found) => (found, true),
        ModelInfoOf::Unmapped => return None,
    };
    let (key, provider) = (&found.key, &found.provider);
    let copied = |field: &str| row.get(field).cloned().unwrap_or_else(|| values.none());
    let provider = || provider.as_deref().map(|provider| values.text(provider));
    let built: IndexMap<String, V> = MODEL_INFO_BASE_FIELDS
        .into_iter()
        .map(|field| {
            let value = match Slot::of(field) {
                Slot::Copied => copied(field),
                Slot::Key => values.text(key),
                Slot::MaxTokens => {
                    match row.get("max_output_tokens").filter(|value| value.truthy()) {
                        Some(output) => output.clone(),
                        None => copied("max_input_tokens"),
                    }
                }
                Slot::TokenPrice => {
                    match (row.get(field).filter(|price| !price.is_none()), unset) {
                        (Some(price), _) => price.clone(),
                        (None, UnsetPrice::Zero) => values.int(0),
                        (None, UnsetPrice::None) => values.none(),
                    }
                }
                Slot::Provider => match (rule, row.get(field)) {
                    (false, Some(declared)) => declared.clone(),
                    (true, declared) => provider()
                        .or_else(|| declared.cloned())
                        .unwrap_or_else(|| values.none()),
                    (false, None) => provider().unwrap_or_else(|| values.none()),
                },
                Slot::NativeStructuredOutput => native_structured_output(|field| row.get(field))
                    .map_or_else(|| values.none(), |flag| values.bool(flag)),
            };
            (field.to_owned(), value)
        })
        .collect();
    let above_threshold: Vec<(String, V)> = row
        .iter()
        .filter(|(field, _)| !built.contains_key(field.as_str()) && is_above_threshold_cost(field))
        .map(|(field, value)| (field.clone(), value.clone()))
        .collect();
    Some(built.into_iter().chain(above_threshold).collect())
}

/// `native_structured_output_support` over a row's fields: a Bedrock row that supports it by default does unless it
/// turns it off, and any other row says so only as a `bool`
pub fn native_structured_output<'a, V: HostValue + 'a>(
    field: impl Fn(&str) -> Option<&'a V>,
) -> Option<bool> {
    if field("supports_bedrock_native_structured_output_by_default").is_some_and(HostValue::truthy)
    {
        let disabled = field("supports_bedrock_native_structured_output")
            .and_then(HostValue::as_bool)
            == Some(false);
        return Some(!disabled);
    }
    field("supports_native_structured_output").and_then(HostValue::as_bool)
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

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::{Value, json};

    use super::*;
    use crate::Found;

    struct Json;

    impl NewValue<Value> for Json {
        fn none(&self) -> Value {
            Value::Null
        }

        fn text(&self, text: &str) -> Value {
            json!(text)
        }

        fn int(&self, number: i64) -> Value {
            json!(number)
        }

        fn bool(&self, flag: bool) -> Value {
            json!(flag)
        }
    }

    /// What a lookup found under `claude-test-1` through `provider`, and its fields
    fn resolved(provider: Option<&str>, row: Value) -> (Found<()>, IndexMap<String, Value>) {
        (
            Found {
                key: "claude-test-1".to_owned(),
                provider: provider.map(str::to_owned),
                row: (),
            },
            serde_json::from_value(row).expect("an object"),
        )
    }

    fn row_of(
        (found, fields): (Found<()>, IndexMap<String, Value>),
    ) -> (ModelInfoOf<()>, IndexMap<String, Value>) {
        (ModelInfoOf::Row(found), fields)
    }

    fn built(
        (found, fields): (ModelInfoOf<()>, IndexMap<String, Value>),
        unset: UnsetPrice,
    ) -> IndexMap<String, Value> {
        model_info_base(&found, &fields, unset, &Json).expect("the model is mapped")
    }

    /// Every `ModelInfoBase` field in Python's order, `None` where the row has nothing, and the matched key and the
    /// input window standing in for `max_tokens`
    #[rstest]
    fn a_row_is_built_into_every_field_in_pythons_order() {
        let fields = built(
            row_of(resolved(
                Some("anthropic"),
                json!({"max_input_tokens": 200000}),
            )),
            UnsetPrice::Zero,
        );

        assert_eq!(
            (
                fields.keys().map(String::as_str).collect::<Vec<_>>(),
                [
                    "key",
                    "max_tokens",
                    "max_input_tokens",
                    "max_output_tokens",
                    "supports_vision"
                ]
                .map(|field| fields.get(field).cloned()),
            ),
            (
                MODEL_INFO_BASE_FIELDS.to_vec(),
                [
                    Some(json!("claude-test-1")),
                    Some(json!(200000)),
                    Some(json!(200000)),
                    Some(Value::Null),
                    Some(Value::Null)
                ],
            )
        );
    }

    #[rstest]
    #[case::the_output_window(json!({"max_input_tokens": 1, "max_output_tokens": 2}), json!(2))]
    #[case::the_input_window_for_a_zero_output(json!({"max_input_tokens": 1, "max_output_tokens": 0}), json!(1))]
    #[case::neither(json!({}), Value::Null)]
    fn max_tokens_is_the_output_window_when_truthy(#[case] row: Value, #[case] expected: Value) {
        let fields = built(row_of(resolved(None, row)), UnsetPrice::Zero);
        assert_eq!(fields.get("max_tokens"), Some(&expected));
    }

    /// A token price the row sets is kept; one it leaves out or sets to `None` reads as the caller asks
    #[rstest]
    #[case::set_and_zero(json!(3e-6), UnsetPrice::Zero, json!(3e-6))]
    #[case::set_and_none(json!(3e-6), UnsetPrice::None, json!(3e-6))]
    #[case::none_read_as_zero(Value::Null, UnsetPrice::Zero, json!(0))]
    #[case::none_kept(Value::Null, UnsetPrice::None, Value::Null)]
    fn an_unset_token_price_reads_as_the_caller_asks(
        #[case] price: Value,
        #[case] unset: UnsetPrice,
        #[case] expected: Value,
    ) {
        let fields = built(
            row_of(resolved(
                None,
                json!({"input_cost_per_token": price, "output_cost_per_token": price}),
            )),
            unset,
        );

        assert_eq!(
            (
                fields.get("input_cost_per_token"),
                fields.get("output_cost_per_token")
            ),
            (Some(&expected), Some(&expected))
        );
    }

    /// A row keeps its own provider, even `None`, and borrows the lookup's when it has none. A capability rule takes
    /// the lookup's provider over its own
    #[rstest]
    #[case::a_row_with_its_own(false, Some("anthropic"), json!({"litellm_provider": "bedrock"}), json!("bedrock"))]
    #[case::a_row_with_none(false, Some("anthropic"), json!({"litellm_provider": null}), Value::Null)]
    #[case::a_row_without_one(false, Some("anthropic"), json!({}), json!("anthropic"))]
    #[case::a_row_and_no_provider(false, None, json!({}), Value::Null)]
    #[case::a_rule_through_a_provider(true, Some("anthropic"), json!({"litellm_provider": "bedrock"}), json!("anthropic"))]
    #[case::a_rule_and_no_provider(true, None, json!({"litellm_provider": "bedrock"}), json!("bedrock"))]
    #[case::a_bare_rule_and_no_provider(true, None, json!({}), Value::Null)]
    fn the_provider_follows_pythons_rule(
        #[case] rule: bool,
        #[case] provider: Option<&str>,
        #[case] row: Value,
        #[case] expected: Value,
    ) {
        let (found, fields) = resolved(provider, row);
        let found = match rule {
            true => ModelInfoOf::Rule(found),
            false => ModelInfoOf::Row(found),
        };
        assert_eq!(
            built((found, fields), UnsetPrice::Zero).get("litellm_provider"),
            Some(&expected)
        );
    }

    /// A row field outside `ModelInfoBase` reaches the built fields only when it names a price above a token
    /// threshold, after every `ModelInfoBase` field
    #[rstest]
    #[case::above_a_threshold("input_cost_per_token_above_300k_tokens", true)]
    #[case::above_a_threshold_in_batches("output_cost_per_token_above_300_tokens_batches", true)]
    #[case::no_threshold_digits("input_cost_per_token_above_k_tokens", false)]
    #[case::no_above("input_cost_per_token_300k_tokens", false)]
    #[case::not_a_price("deployment_notes", false)]
    fn a_field_outside_the_schema_is_kept_only_above_a_threshold(
        #[case] field: &str,
        #[case] kept: bool,
    ) {
        let fields = built(
            row_of(resolved(None, json!({ field: 1e-6 }))),
            UnsetPrice::Zero,
        );
        assert_eq!(
            (fields.contains_key(field), fields.len()),
            (kept, MODEL_INFO_BASE_FIELDS.len() + usize::from(kept))
        );
    }

    #[rstest]
    #[case::by_default(json!({"supports_bedrock_native_structured_output_by_default": true}), Some(true))]
    #[case::turned_off(json!({"supports_bedrock_native_structured_output_by_default": true, "supports_bedrock_native_structured_output": false}), Some(false))]
    #[case::a_falsy_default(json!({"supports_bedrock_native_structured_output_by_default": 0, "supports_native_structured_output": true}), Some(true))]
    #[case::declared(json!({"supports_native_structured_output": false}), Some(false))]
    #[case::declared_as_text(json!({"supports_native_structured_output": "yes"}), None)]
    #[case::unset(json!({}), None)]
    fn native_structured_output_follows_the_bedrock_default(
        #[case] row: Value,
        #[case] expected: Option<bool>,
    ) {
        let row: IndexMap<String, Value> = serde_json::from_value(row).expect("an object");
        assert_eq!(native_structured_output(|field| row.get(field)), expected);
    }

    /// The built field is the rule's answer, `None` when it has none
    #[rstest]
    #[case::an_answer(json!({"supports_bedrock_native_structured_output_by_default": true}), json!(true))]
    #[case::no_answer(json!({}), Value::Null)]
    fn the_native_structured_output_field_is_the_rules_answer(
        #[case] row: Value,
        #[case] expected: Value,
    ) {
        let fields = built(row_of(resolved(None, row)), UnsetPrice::Zero);
        assert_eq!(
            fields.get("supports_native_structured_output"),
            Some(&expected)
        );
    }

    #[rstest]
    fn an_unmapped_model_builds_nothing() {
        assert_eq!(
            model_info_base::<Value, ()>(
                &ModelInfoOf::Unmapped,
                &IndexMap::new(),
                UnsetPrice::Zero,
                &Json
            ),
            None
        );
    }
}
