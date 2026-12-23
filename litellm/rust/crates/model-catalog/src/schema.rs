use std::collections::BTreeMap;

use litellm_cost::money::{DiscountMultiplier, Multiplier, UnitPrice};
use schemars::{JsonSchema, Schema};
use serde_json::{Map, Value, json};

use crate::fallback::FallbackGeneralizations;
use crate::wire::{
    Attributes, DATING_KEYS, EFFECTIVE_AT_PATTERN, OffPeakWindow, SearchContextCostPerQuery,
    UtcHours,
};

#[derive(JsonSchema)]
#[schemars(rename = "ModelEntry")]
struct ModelEntry {
    #[serde(flatten)]
    _attributes: Attributes,
    #[serde(flatten)]
    _blocks: PriceBlocks,
    #[serde(flatten)]
    _schedule: Schedule,
}

#[derive(JsonSchema)]
#[allow(dead_code)]
struct PriceBlocks {
    output_cost_per_video_clip: Option<BTreeMap<String, BTreeMap<String, UnitPrice>>>,
    /// USD cost per billable guardrail unit, keyed by the provider's usage counter name (e.g. Bedrock's contentPolicyUnits).
    guardrail_cost_per_unit: Option<BTreeMap<String, UnitPrice>>,
    /// Rates that replace the same-named base fields while the request falls inside the stated UTC windows.
    off_peak_pricing: Option<OffPeakPricing>,
    /// Multiplier applied to all token costs when served from a non-global Vertex AI endpoint (e.g. 1.10 = +10%).
    regional_endpoint_uplift_multiplier: Option<Multiplier>,
    /// Multiplier applied to all token costs for EU data residency (e.g. 1.10 = +10%).
    regional_processing_uplift_multiplier_eu: Option<Multiplier>,
    /// Multiplier applied to all token costs for US data residency (e.g. 1.10 = +10%).
    regional_processing_uplift_multiplier_us: Option<Multiplier>,
    /// Multiplier applied to all token costs when served from the OpenAI FedRAMP endpoint (e.g. 1.10 = +10%).
    fedramp_uplift_multiplier: Option<Multiplier>,
    /// Multiplier applied to all token costs of an OpenAI background request with a 2-hour completion window on Standard processing (e.g. 0.70 = -30%).
    background_completion_window_discount_multiplier_2h: Option<DiscountMultiplier>,
    /// Multiplier applied to all token costs of an OpenAI background request with an 8-hour completion window on Standard processing (e.g. 0.60 = -40%).
    background_completion_window_discount_multiplier_8h: Option<DiscountMultiplier>,
    /// USD cost per web search query, keyed by search context size.
    search_context_cost_per_query: Option<SearchContextCostPerQuery>,
    /// Context-length or result-count tiered rates; each tier's costs apply within its range.
    tiered_pricing: Option<Vec<TieredRate>>,
}

#[derive(JsonSchema)]
#[allow(dead_code)]
struct Schedule {
    /// Price changes the provider announced for a date. Once an hour, every entry whose time has passed replaces the prices it names on the row, oldest first.
    scheduled_pricing: Option<Vec<ScheduledPriceChange>>,
}

/// The prices and price blocks that replace the row's same-named ones from `effective_at` on. A null removes the row's.
#[derive(JsonSchema)]
#[allow(dead_code)]
struct ScheduledPriceChange {
    /// A timestamp to the second with Z or a UTC offset (YYYY-MM-DDTHH:MM:SSZ). A calendar date with no time is refused.
    effective_at: String,
    /// Where the provider announced the change.
    source: Option<String>,
    #[serde(flatten)]
    _blocks: PriceBlocks,
    web_search_tool_cost_per_query: Option<SearchContextCostPerQuery>,
}

/// Rates that replace the same-named base fields inside the stated UTC windows.
#[derive(JsonSchema)]
#[allow(dead_code)]
struct OffPeakPricing {
    hours_utc: Option<UtcHours>,
    windows: Option<Vec<OffPeakWindow>>,
    weekday_timezone: Option<String>,
}

/// One tier of a context-length or result-count tiered rate.
#[derive(JsonSchema)]
#[allow(dead_code)]
struct TieredRate {
    range: Option<[u64; 2]>,
    max_results_range: Option<[u64; 2]>,
}

#[derive(JsonSchema)]
#[allow(dead_code)]
struct RegistryDocument {
    sample_spec: Option<Map<String, Value>>,
    fallback_generalizations: Option<FallbackGeneralizations>,
}

pub(crate) const FLAT_KEY_PATTERN: &str = concat!(
    r"^(",
    r"input_cost_per_((audio_|image_|video_)?token|character|image|pixel|query|request|second|text_message|audio_per_second|video_per_second(_above_\d+s_interval)?)",
    r"|output_cost_per_((audio_|image_|video_|reasoning_)?token|character|image(_\d+(\.\d+)?K?)?|pixel|second(_\d+[pk])?|video|video_per_second|billable_unit)",
    r"|cache_read_input_(audio_|image_|video_)?token_cost",
    r"|explicit_cache_read_input_token_cost",
    r"|cache_creation_input_(audio_|image_|video_)?token_cost(_above_1hr|_above_12hr)?",
    r"|annotation_cost_per_page|citation_cost_per_token|code_interpreter_cost_per_session",
    r"|google_maps_grounding_cost_per_query|ocr_cost_per_credit|ocr_cost_per_page|cost_per_second",
    r"|browser_open_cost_per_request|cost_per_additional_result",
    r")(_above_\d+k?_tokens)?(_(priority|flex|ultrafast|balanced|batches|decisions))?$",
);

/// JSON Schema for one model entry, including registry validation constraints.
pub fn model_entry_json_schema() -> Schema {
    let mut schema = serde_json::to_value(schemars::schema_for!(ModelEntry))
        .expect("derived model schema serializes");
    remove_nullable_optional_fields(&mut schema);
    decorate_model_entry(&mut schema);
    Schema::from(
        schema
            .as_object()
            .expect("derived schema is an object")
            .clone(),
    )
}

/// JSON Schema for the complete model prices registry document.
pub fn registry_json_schema() -> Schema {
    let mut entry = model_entry_json_schema().as_value().clone();
    let mut definitions = take_definitions(&mut entry);
    entry.as_object_mut().unwrap().remove("$schema");
    definitions.insert("modelEntry".into(), entry);

    let mut registry = serde_json::to_value(schemars::schema_for!(RegistryDocument))
        .expect("derived registry schema serializes");
    remove_nullable_optional_fields(&mut registry);
    definitions.extend(take_definitions(&mut registry));
    let root = registry.as_object_mut().unwrap();
    root.insert(
        "title".into(),
        "LiteLLM model prices and context window registry".into(),
    );
    definitions.insert(
        "aliasRow".into(),
        json!({
            "type": "object",
            "required": ["alias_of"],
            "properties": {"alias_of": {"type": "string"}},
            "additionalProperties": false,
        }),
    );
    root.insert(
        "additionalProperties".into(),
        json!({"anyOf": [{"$ref": "#/$defs/modelEntry"}, {"$ref": "#/$defs/aliasRow"}]}),
    );
    root.insert("$defs".into(), Value::Object(definitions));
    Schema::from(root.clone())
}

fn take_definitions(schema: &mut Value) -> Map<String, Value> {
    schema
        .as_object_mut()
        .unwrap()
        .remove("$defs")
        .and_then(|value| value.as_object().cloned())
        .unwrap_or_default()
}

fn remove_nullable_optional_fields(value: &mut Value) {
    match value {
        Value::Array(values) => values.iter_mut().for_each(remove_nullable_optional_fields),
        Value::Object(map) => {
            map.values_mut().for_each(remove_nullable_optional_fields);
            if let Some(Value::Array(types)) = map.get_mut("type") {
                types.retain(|value| value != "null");
                if types.len() == 1 {
                    let only = types[0].clone();
                    map.insert("type".into(), only);
                }
            }
            if let Some(Value::Array(branches)) = map.get_mut("anyOf") {
                branches.retain(|branch| branch.get("type") != Some(&Value::String("null".into())));
                if branches.len() == 1 {
                    let only = branches[0]
                        .as_object()
                        .expect("schema branch is an object")
                        .clone();
                    map.remove("anyOf");
                    map.extend(only);
                }
            }
        }
        _ => {}
    }
}

fn decorate_model_entry(schema: &mut Value) {
    let rates = json!({FLAT_KEY_PATTERN: {"type": "number", "minimum": 0}});
    let object = schema.as_object_mut().unwrap();
    let chat_model_configs = chat_model_config_definitions(object);
    object.insert("required".into(), json!(["litellm_provider"]));
    object.insert("not".into(), json!({"required": ["alias_of"]}));
    object.insert("additionalProperties".into(), Value::Bool(true));
    object.insert(
        "patternProperties".into(),
        json!({
            FLAT_KEY_PATTERN: {"type": "number", "minimum": 0},
            "^supports_": {"type": "boolean"},
        }),
    );
    let definitions = object.get_mut("$defs").unwrap().as_object_mut().unwrap();
    for definition in ["OffPeakPricing", "TieredRate"] {
        definitions[definition]["patternProperties"] = rates.clone();
        definitions[definition]["additionalProperties"] = Value::Bool(false);
    }
    definitions["ScheduledPriceChange"]["patternProperties"] =
        json!({FLAT_KEY_PATTERN: {"type": ["number", "null"], "minimum": 0}});
    let scheduled_blocks = definitions["ScheduledPriceChange"]["properties"]
        .as_object_mut()
        .unwrap()
        .iter_mut()
        .filter(|(key, _)| !DATING_KEYS.contains(&key.as_str()));
    for (_, block) in scheduled_blocks {
        *block = json!({"anyOf": [block.take(), {"type": "null"}]});
    }
    definitions["ScheduledPriceChange"]["additionalProperties"] = Value::Bool(false);
    definitions["ScheduledPriceChange"]["not"] =
        json!({"propertyNames": {"enum": ["effective_at", "source"]}});
    definitions["ScheduledPriceChange"]["properties"]["effective_at"]["pattern"] =
        json!(EFFECTIVE_AT_PATTERN);
    definitions["OffPeakPricing"]["anyOf"] = json!([
        {"required": ["hours_utc"]},
        {"required": ["windows"]}
    ]);
    definitions["OffPeakPricing"]["properties"]["windows"]["minItems"] = json!(1);
    definitions["OffPeakWindow"]["properties"]["weekdays"]["minItems"] = json!(1);
    definitions["UtcHours"]["anyOf"][1]["minItems"] = json!(1);
    for name in chat_model_configs {
        let properties = definitions[&name]["properties"].as_object_mut().unwrap();
        for property in properties.values_mut() {
            *property = json!({"anyOf": [property.take(), {"type": "null"}]});
        }
    }
}

/// The `<provider>_chat_model_config` definitions, where a key written as null makes Python read null, ahead of the
/// row's flat field and the provider's default, while a key left out falls back to them.
fn chat_model_config_definitions(entry: &Map<String, Value>) -> Vec<String> {
    entry["properties"]
        .as_object()
        .unwrap()
        .iter()
        .filter(|(key, _)| key.ends_with("_chat_model_config"))
        .filter_map(|(_, property)| {
            property["$ref"]
                .as_str()?
                .strip_prefix("#/$defs/")
                .map(str::to_owned)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use std::collections::BTreeSet;

    use super::{FLAT_KEY_PATTERN, model_entry_json_schema};
    use crate::wire::{DATING_KEYS, FlatKey, SCHEDULED_PRICE_BLOCKS};

    #[rstest]
    #[case::calendar_date("2026-12-01", false)]
    #[case::zulu("2026-12-01T00:00:00Z", true)]
    #[case::offset("2026-12-01T00:00:00-08:00", true)]
    #[case::leap_day("2028-02-29T00:00:00Z", true)]
    #[case::no_offset("2026-12-01T00:00:00", false)]
    #[case::a_day_the_month_lacks("2026-02-30T00:00:00Z", false)]
    #[case::month_thirteen("2026-13-01T00:00:00Z", false)]
    #[case::day_thirty_one_of_april("2026-04-31T00:00:00Z", false)]
    #[case::hour_twenty_five("2026-12-01T25:00:00Z", false)]
    #[case::no_seconds("2026-12-01T00:00Z", false)]
    #[case::latest_offset("2026-12-01T00:00:00+23:59", true)]
    #[case::offset_of_a_whole_day("2026-12-01T00:00:00+24:00", false)]
    #[case::offset_minute_sixty("2026-12-01T00:00:00+05:60", false)]
    #[case::year_one("0001-12-01T00:00:00Z", true)]
    #[case::year_zero("0000-12-01T00:00:00Z", false)]
    #[case::words("next tuesday", false)]
    #[case::us_order("12/01/2026", false)]
    fn the_schema_checks_how_effective_at_is_written(#[case] written: &str, #[case] valid: bool) {
        let validator = jsonschema::validator_for(model_entry_json_schema().as_value()).unwrap();
        let row = serde_json::json!({
            "litellm_provider": "openai",
            "scheduled_pricing": [{"effective_at": written, "input_cost_per_token": 1e-6}],
        });

        assert_eq!(validator.is_valid(&row), valid);
    }

    #[rstest]
    #[case::a_price_and_a_block(serde_json::json!({
        "effective_at": "2026-12-01T00:00:00Z", "source": "https://example.com", "input_cost_per_token": null,
        "tiered_pricing": [{"range": [0, 1000], "input_cost_per_token": 1e-6}]
    }), true)]
    #[case::a_removed_tier_block(serde_json::json!({"effective_at": "2026-12-01T00:00:00Z", "tiered_pricing": null}), true)]
    #[case::a_removed_search_block(
        serde_json::json!({"effective_at": "2026-12-01T00:00:00Z", "search_context_cost_per_query": null}),
        true
    )]
    #[case::a_web_search_tool_price(
        serde_json::json!({
            "effective_at": "2026-12-01T00:00:00Z",
            "web_search_tool_cost_per_query": {"search_context_size_medium": 0.01}
        }),
        true
    )]
    #[case::a_removed_web_search_tool_block(
        serde_json::json!({"effective_at": "2026-12-01T00:00:00Z", "web_search_tool_cost_per_query": null}),
        true
    )]
    #[case::a_web_search_tool_price_for_an_unknown_size(
        serde_json::json!({
            "effective_at": "2026-12-01T00:00:00Z",
            "web_search_tool_cost_per_query": {"search_context_size_huge": 0.01}
        }),
        false
    )]
    #[case::other_price_blocks(
        serde_json::json!({
            "effective_at": "2026-12-01T00:00:00Z",
            "off_peak_pricing": {"hours_utc": "16:30-00:30", "input_cost_per_token": 1e-6},
            "guardrail_cost_per_unit": {"contentPolicyUnits": 0.01},
            "output_cost_per_video_clip": {"5s": {"720p": 0.15}},
            "regional_processing_uplift_multiplier_eu": 1.1,
            "background_completion_window_discount_multiplier_8h": 0.5
        }),
        true
    )]
    #[case::a_removed_off_peak_block(
        serde_json::json!({"effective_at": "2026-12-01T00:00:00Z", "off_peak_pricing": null}),
        true
    )]
    #[case::off_peak_rates_without_hours(
        serde_json::json!({"effective_at": "2026-12-01T00:00:00Z", "off_peak_pricing": {"input_cost_per_token": 1e-6}}),
        false
    )]
    #[case::a_price_only_the_dashboard_shows(
        serde_json::json!({"effective_at": "2026-12-01T00:00:00Z", "input_dbu_cost_per_token": 1e-6}),
        false
    )]
    #[case::a_null_source(
        serde_json::json!({"effective_at": "2026-12-01T00:00:00Z", "source": null, "input_cost_per_token": 1e-6}),
        false
    )]
    #[case::no_price(serde_json::json!({"effective_at": "2026-12-01T00:00:00Z"}), false)]
    #[case::a_source_and_no_price(
        serde_json::json!({"effective_at": "2026-12-01T00:00:00Z", "source": "https://example.com"}),
        false
    )]
    #[case::no_date(serde_json::json!({"input_cost_per_token": 1e-6}), false)]
    #[case::not_a_price(serde_json::json!({"effective_at": "2026-12-01T00:00:00Z", "max_tokens": 5}), false)]
    #[case::negative_price(serde_json::json!({"effective_at": "2026-12-01T00:00:00Z", "input_cost_per_token": -1}), false)]
    fn the_schema_checks_a_scheduled_entry(#[case] entry: serde_json::Value, #[case] valid: bool) {
        let validator = jsonschema::validator_for(model_entry_json_schema().as_value()).unwrap();
        let row = serde_json::json!({"litellm_provider": "openai", "scheduled_pricing": [entry]});

        assert_eq!(validator.is_valid(&row), valid);
    }

    #[rstest]
    fn the_schema_takes_the_scheduled_blocks_the_guard_reads() {
        let schema = model_entry_json_schema();
        let properties = schema.as_value()["$defs"]["ScheduledPriceChange"]["properties"]
            .as_object()
            .unwrap();

        assert_eq!(
            properties
                .keys()
                .map(String::as_str)
                .collect::<BTreeSet<_>>(),
            DATING_KEYS
                .into_iter()
                .chain(SCHEDULED_PRICE_BLOCKS)
                .collect::<BTreeSet<_>>()
        );
    }

    #[rstest]
    #[case::an_unset_flag("anthropic_chat_model_config", serde_json::json!({"thinking_on_by_default": null}), true)]
    #[case::an_unset_price("gemini_chat_model_config", serde_json::json!({"output_cost_per_reasoning_token": null}), true)]
    #[case::a_flag("anthropic_chat_model_config", serde_json::json!({"thinking_on_by_default": false}), true)]
    #[case::a_flag_that_is_text("anthropic_chat_model_config", serde_json::json!({"thinking_on_by_default": "no"}), false)]
    #[case::a_negative_price("anthropic_chat_model_config", serde_json::json!({"input_cost_per_second": -1}), false)]
    #[case::an_unknown_key("anthropic_chat_model_config", serde_json::json!({"thinking_by_default": null}), false)]
    fn the_schema_lets_a_chat_model_config_unset_a_key(
        #[case] block: &str,
        #[case] config: serde_json::Value,
        #[case] valid: bool,
    ) {
        let validator = jsonschema::validator_for(model_entry_json_schema().as_value()).unwrap();
        let row = serde_json::json!({"litellm_provider": "anthropic", block: config});

        assert_eq!(validator.is_valid(&row), valid);
    }

    #[rstest]
    #[case::input_token("input_cost_per_token")]
    #[case::cache_write_one_hour_band(
        "cache_creation_input_token_cost_above_1hr_above_200k_tokens"
    )]
    #[case::image_label("output_cost_per_image_0.5K")]
    #[case::resolution_tier("output_cost_per_second_4k_flex")]
    #[case::feature_batch("annotation_cost_per_page_batches")]
    #[case::video_interval("input_cost_per_video_per_second_above_8s_interval")]
    #[case::explicit_cache_read("explicit_cache_read_input_token_cost")]
    #[case::billable_unit("output_cost_per_billable_unit")]
    #[case::billable_unit_is_output_only("input_cost_per_billable_unit")]
    #[case::video("output_cost_per_video")]
    #[case::video_is_output_only("input_cost_per_video")]
    #[case::wall_clock("cost_per_second")]
    #[case::unused_meter("cost_per_token")]
    #[case::other_currency("input_dbu_cost_per_token")]
    #[case::typo("input_cost_per_tokne")]
    #[case::read_has_no_ttl("cache_read_input_token_cost_above_1hr")]
    #[case::interval_on_a_token_meter("input_cost_per_token_above_8s_interval")]
    fn flat_key_pattern_agrees_with_the_parser(#[case] key: &str) {
        let schema = serde_json::json!({
            "type": "object",
            "patternProperties": {FLAT_KEY_PATTERN: {}},
            "additionalProperties": false,
        });
        let validator = jsonschema::validator_for(&schema).unwrap();

        assert_eq!(
            validator.is_valid(&serde_json::json!({key: 1})),
            FlatKey::parse(key).is_some()
        );
    }
}
