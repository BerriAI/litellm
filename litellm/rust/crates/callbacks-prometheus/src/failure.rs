//! `async_log_failure_event` of Python's `PrometheusLogger`: a failed attempt counted as an MCP
//! tool call when the model was given its tool error, as a failed request, then as a zero-cost
//! request when its cost was zero.

use std::cell::RefCell;

use litellm_callbacks::CallbackError;
use serde_json::Value;

use crate::{
    attempt::{AttemptFacts, py},
    emit::{Emitter, callback_error},
    labels::LabelValues,
    success::{LogLine, Success, get, metadata, metadata_item},
};

/// One failed attempt being recorded.
pub(crate) struct Failure<'a> {
    /// Where the series are recorded.
    pub(crate) emit: Emitter<'a>,
    /// The attempt.
    pub(crate) facts: &'a AttemptFacts,
    /// The lines the step logs.
    pub(crate) logs: &'a RefCell<Vec<LogLine>>,
}

impl Failure<'_> {
    /// Records the failure, stopping where Python raises.
    pub(crate) fn run(&self) -> Result<(), CallbackError> {
        let facts = self.facts;
        let identity = metadata(facts)?;
        let labels = &facts.deployment_labels;
        let user_id = metadata_item(identity, "user_api_key_user_id", identity.user_id.as_ref())?;
        let hashed_api_key =
            metadata_item(identity, "user_api_key_hash", identity.key_hash.as_ref())?;
        let api_key_alias =
            metadata_item(identity, "user_api_key_alias", identity.key_alias.as_ref())?;
        let team = metadata_item(identity, "user_api_key_team_id", identity.team_id.as_ref())?;
        let team_alias = metadata_item(
            identity,
            "user_api_key_team_alias",
            identity.team_alias.as_ref(),
        )?;
        let values = LabelValues {
            custom_metadata_labels: facts.custom_metadata_labels(),
            ..LabelValues::default()
        }
        .with("end_user", facts.end_user_id())
        .with("hashed_api_key", hashed_api_key)
        .with("api_key_alias", api_key_alias)
        .with("model", facts.model.clone())
        .with("team", team)
        .with("team_alias", team_alias)
        .with("project_id", py(identity.project_id.as_ref()))
        .with("project_alias", py(identity.project_alias.as_ref()))
        .with("user", user_id)
        .with(
            "model_id",
            labels.get("model_id").cloned().unwrap_or(Value::from("")),
        )
        .with("requested_model", get(labels, "model_group").clone())
        .with("api_provider", get(labels, "custom_llm_provider").clone());
        let success = Success {
            emit: Emitter {
                store: self.emit.store,
                settings: self.emit.settings,
            },
            facts,
            input_sequence_length: Value::Null,
            logs: self.logs,
        };
        if facts.is_tool_error_answered_to_model {
            success.mcp_tool_call(&values, &Value::from(0))?;
        }
        let context = values
            .checked_context(facts.settings())
            .map_err(callback_error)?;
        self.emit
            .inc("litellm_llm_api_failed_requests_metric", &context, 1.0)?;
        success.zero_cost(&values)
    }
}
