use std::collections::BTreeSet;

use serde_json::json;

use crate::error::Error;
use crate::model::Model;
use crate::wire::Fields;

const LITELLM_PROVIDER: &str = "litellm_provider";

/// The cost map row a deployment's model resolves to with the deployment's `model_info` written
/// over it, as Python's router registers a deployment into `litellm.model_cost`, read into types.
#[derive(Debug, Default)]
pub struct DeploymentModel {
    pub row: Model,
    /// The fields the deployment's `model_info` sets, which win over every other source.
    pub declared: BTreeSet<String>,
    /// Why the deployment's `model_info` was left out of `row`, empty when it was written over it.
    pub refused: Vec<Error>,
}

impl DeploymentModel {
    /// `row` with `model_info` written over it, `provider` its `litellm_provider` when neither
    /// names one, as `register_model(custom_llm_provider=...)` fills it. A `model_info` the merged
    /// row cannot be read with is left out whole.
    pub fn registered(row: Option<&Fields>, model_info: &Fields, provider: &str) -> Self {
        let base: Fields = [(LITELLM_PROVIDER.to_owned(), json!(provider))]
            .into_iter()
            .chain(
                row.into_iter()
                    .flatten()
                    .map(|(key, value)| (key.clone(), value.clone())),
            )
            .collect();
        let merged: Fields = base
            .iter()
            .chain(model_info)
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        match Model::from_fields(&merged) {
            Ok(row) => Self {
                row,
                declared: model_info.keys().cloned().collect(),
                refused: Vec::new(),
            },
            Err(refused) => Self {
                row: Model::from_fields(&base).unwrap_or_default(),
                declared: BTreeSet::new(),
                refused,
            },
        }
    }

    /// A capability flag the deployment's `model_info` sets, `None` when it leaves it to the cost
    /// map.
    pub fn declared_flag(&self, name: &str) -> Option<bool> {
        if !self.declared.contains(name) {
            return None;
        }
        match name {
            "thinking_always_on" => self.row.attributes.thinking_always_on,
            "thinking_on_by_default" => self.row.attributes.thinking_on_by_default,
            _ => self.row.capabilities.get(name).copied(),
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::{Value, json};

    use super::DeploymentModel;
    use crate::wire::Fields;

    fn fields(value: Value) -> Fields {
        serde_json::from_value(value).unwrap()
    }

    fn registered(row: Option<Value>, model_info: Value) -> DeploymentModel {
        DeploymentModel::registered(row.map(fields).as_ref(), &fields(model_info), "anthropic")
    }

    #[rstest]
    fn model_info_is_written_over_the_cost_map_row() {
        let model = registered(
            Some(
                json!({"litellm_provider": "bedrock", "max_input_tokens": 100, "supports_vision": true}),
            ),
            json!({"max_input_tokens": 50, "supports_reasoning": true}),
        );

        assert_eq!(
            (
                model.row.attributes.litellm_provider.as_deref(),
                model.row.attributes.max_input_tokens,
                model.row.capabilities.get("supports_vision").copied(),
                model.declared_flag("supports_reasoning"),
                model.declared_flag("supports_vision"),
            ),
            (Some("bedrock"), Some(50), Some(true), Some(true), None)
        );
    }

    #[rstest]
    fn a_model_no_row_matches_takes_the_deployment_provider() {
        let model = registered(None, json!({"supports_reasoning": true}));

        assert_eq!(
            (
                model.row.attributes.litellm_provider.as_deref(),
                model.declared_flag("supports_reasoning"),
                model.refused.len(),
            ),
            (Some("anthropic"), Some(true), 0)
        );
    }

    #[rstest]
    #[case::thinking_always_on("thinking_always_on")]
    #[case::thinking_on_by_default("thinking_on_by_default")]
    fn a_thinking_attribute_is_a_declared_flag(#[case] name: &str) {
        let model = registered(None, json!({name: true}));

        assert_eq!(model.declared_flag(name), Some(true));
    }

    #[rstest]
    fn a_model_info_that_does_not_read_is_left_out_whole() {
        let model = registered(
            Some(json!({"litellm_provider": "anthropic", "max_input_tokens": 100})),
            json!({"max_input_tokens": 50, "supports_reasoning": "yes"}),
        );

        assert_eq!(
            (
                model.row.attributes.max_input_tokens,
                model.declared_flag("supports_reasoning"),
                model.refused.is_empty(),
            ),
            (Some(100), None, false)
        );
    }
}
