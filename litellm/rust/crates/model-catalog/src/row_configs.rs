//! The typed config objects a cost map row carries (`anthropic_chat_model_config`, ...), read into the flat names the
//! rest of a row uses, as Python's `row_configs.py` does.
//!
//! A key the object writes answers before the row's flat field, a written `null` included. A key it leaves out falls
//! to the flat field, then to the config type's default, then to a matching capability rule. Prices are not read here,
//! since billing reads the flat price fields. The Gemini, Vertex AI, OpenAI and Fireworks AI objects are not read yet.

use serde::Deserialize;
use serde_json::Value;

use crate::wire::{
    AnthropicChatModelCostMapConfig, AnthropicProviderCostMapConfig, BedrockProviderCostMapConfig,
    Fields,
};

/// One config object a row may carry, with the flat names of the keys it spells differently.
struct RowConfig {
    row_key: &'static str,
    parses: fn(&Value) -> bool,
    renamed: &'static [(&'static str, &'static str)],
    on_by_default: &'static [&'static str],
}

const COMPACTION: (&str, &str) = ("supports_compaction", "supports_anthropic_compaction");

const ROW_CONFIGS: [RowConfig; 3] = [
    RowConfig {
        row_key: "anthropic_chat_model_config",
        parses: |object| AnthropicChatModelCostMapConfig::deserialize(object).is_ok(),
        renamed: &[("computer_use_tool_type", "anthropic_computer_use_tool_type")],
        on_by_default: &[
            "supports_adaptive_thinking",
            "supports_per_turn_effort",
            "thinking_on_by_default",
        ],
    },
    RowConfig {
        row_key: "anthropic_provider_config",
        parses: |object| AnthropicProviderCostMapConfig::deserialize(object).is_ok(),
        renamed: &[COMPACTION],
        on_by_default: &[],
    },
    RowConfig {
        row_key: "bedrock_provider_config",
        parses: |object| BedrockProviderCostMapConfig::deserialize(object).is_ok(),
        renamed: &[
            COMPACTION,
            (
                "converse_reasoning_signer",
                "bedrock_converse_reasoning_signer",
            ),
            (
                "converse_supports_strict_tools",
                "bedrock_converse_supports_strict_tools",
            ),
            (
                "invoke_takes_openai_chat_body",
                "bedrock_invoke_takes_openai_chat_body",
            ),
            (
                "output_config_effort_ceiling",
                "bedrock_output_config_effort_ceiling",
            ),
            (
                "supports_chat_completions_minimal_reasoning_effort",
                "supports_bedrock_chat_completions_minimal_reasoning_effort",
            ),
            (
                "supports_converse_cache_point",
                "supports_bedrock_converse_cache_point",
            ),
            (
                "supports_converse_reasoning_effort_block",
                "supports_bedrock_converse_reasoning_effort_block",
            ),
            (
                "supports_converse_tool_max_items_above_10000",
                "bedrock_supports_converse_tool_max_items_above_10000",
            ),
            (
                "supports_converse_tool_result_images",
                "supports_bedrock_converse_tool_result_images",
            ),
            (
                "supports_converse_ultrafast_service_tier",
                "bedrock_supports_converse_ultrafast_service_tier",
            ),
            (
                "supports_converse_unsigned_reasoning_replay",
                "bedrock_supports_converse_unsigned_reasoning_replay",
            ),
            (
                "supports_invoke_messages",
                "supports_bedrock_invoke_messages",
            ),
            ("supports_invoke_prompt", "supports_bedrock_invoke_prompt"),
            (
                "supports_native_structured_output_by_default",
                "supports_bedrock_native_structured_output_by_default",
            ),
            (
                "supports_runtime_chat_completions_inline_reasoning",
                "supports_bedrock_runtime_chat_completions_inline_reasoning",
            ),
            (
                "supports_runtime_chat_completions_response_format",
                "supports_bedrock_runtime_chat_completions_response_format",
            ),
            (
                "supports_runtime_chat_completions_tools_with_reasoning",
                "supports_bedrock_runtime_chat_completions_tools_with_reasoning",
            ),
            (
                "supports_tool_call_streaming",
                "bedrock_supports_tool_call_streaming",
            ),
            (
                "supports_tool_cache_point",
                "supports_bedrock_tool_cache_point",
            ),
        ],
        on_by_default: &[],
    },
];

/// `row` as `get_model_info` serves it, over the fields a capability rule fills in. An object that
/// does not parse is ignored whole.
pub fn with_row_configs(row: &Fields, rule_filled: Fields) -> Fields {
    let configs: Vec<(&RowConfig, &Fields)> = ROW_CONFIGS
        .iter()
        .filter_map(|config| {
            let object = row.get(config.row_key)?;
            let written = object.as_object()?;
            (config.parses)(object).then_some((config, written))
        })
        .collect();
    let defaults = configs.iter().flat_map(|(config, written)| {
        config
            .on_by_default
            .iter()
            .filter(|key| !written.contains_key(**key))
            .map(|key| ((*key).to_owned(), Value::Bool(true)))
    });
    let written = configs.iter().flat_map(|(config, written)| {
        written
            .iter()
            .filter(|(key, _)| !key.contains("cost"))
            .map(|(key, value)| (config.flat_name(key).to_owned(), value.clone()))
    });
    rule_filled
        .into_iter()
        .chain(defaults)
        .chain(row.clone())
        .chain(written)
        .collect()
}

impl RowConfig {
    fn flat_name<'a>(&self, key: &'a str) -> &'a str {
        self.renamed
            .iter()
            .find(|(own, _)| *own == key)
            .map_or(key, |(_, flat)| flat)
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::{Value, json};

    use super::with_row_configs;

    #[rstest]
    #[case::object_over_the_flat_field(
        json!({"supports_output_config": false, "anthropic_chat_model_config": {"supports_output_config": true}}),
        "supports_output_config",
        json!(true)
    )]
    #[case::written_null_over_the_rule(
        json!({"anthropic_chat_model_config": {"supports_per_turn_effort": null}}),
        "supports_per_turn_effort",
        json!(null)
    )]
    #[case::flat_field_over_the_default(
        json!({"supports_adaptive_thinking": false, "anthropic_chat_model_config": {}}),
        "supports_adaptive_thinking",
        json!(false)
    )]
    #[case::default_for_a_key_nothing_writes(
        json!({"anthropic_chat_model_config": {}}),
        "supports_adaptive_thinking",
        json!(true)
    )]
    #[case::rule_without_an_object(json!({}), "supports_per_turn_effort", json!(true))]
    #[case::object_with_an_unknown_key(
        json!({"supports_output_config": false, "anthropic_chat_model_config": {"supports_output_config": true, "unknown": 1}}),
        "supports_output_config",
        json!(false)
    )]
    #[case::renamed_key(
        json!({"bedrock_provider_config": {"output_config_effort_ceiling": "high"}}),
        "bedrock_output_config_effort_ceiling",
        json!("high")
    )]
    #[case::renamed_claude_key(
        json!({"anthropic_chat_model_config": {"computer_use_tool_type": "computer_20251124"}}),
        "anthropic_computer_use_tool_type",
        json!("computer_20251124")
    )]
    #[case::price_stays_flat(
        json!({"input_cost_per_second": 1.0, "anthropic_chat_model_config": {"input_cost_per_second": 2.0}}),
        "input_cost_per_second",
        json!(1.0)
    )]
    fn a_row_reads_as_its_objects_flat_fields_defaults_and_rules_in_that_order(
        #[case] row: Value,
        #[case] field: &str,
        #[case] expected: Value,
    ) {
        let rule = json!({"supports_per_turn_effort": true});

        let read = with_row_configs(row.as_object().unwrap(), rule.as_object().unwrap().clone());

        assert_eq!(read[field], expected);
    }
}
