//! Recording an attempt whose contract fields the host read itself, as the Python proxy reads them
//! in `derivations.py`, along with the call's `StandardLoggingPayload`.

use litellm_callbacks::{CallbackError, Field, HookInput, MetadataLabel};
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::{
    Attempt, AttemptFacts, Event, HostFacts, Moment, Prometheus, attempt::Timestamps,
    labels::Settings,
};

/// What the host reads for an attempt besides its contract fields.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostReadings {
    /// The logger's settings.
    pub settings: Settings,
    /// The host's clock, in naive microseconds since the epoch.
    pub now_us: i64,
    /// `timestamp()` of the call's times.
    pub timestamps: Timestamps,
    /// The custom metadata labels of the gauges.
    pub gauge_metadata_labels: Vec<MetadataLabel>,
    /// The reason the provider's content filter blocked or cut short the response.
    pub provider_filter_reason: Option<String>,
    /// Whether the attempt failed with an MCP tool error the model was given as the tool's result.
    pub is_tool_error_answered_to_model: bool,
}

/// The payload's `cache_hit` as `_increment_cache_metrics` reads it: `None` asks nothing of the
/// cache, `True` is a hit and anything else a miss.
pub fn cache_hit(payload: &Value) -> Option<bool> {
    match &payload["cache_hit"] {
        Value::Null => None,
        Value::Bool(true) => Some(true),
        _ => Some(false),
    }
}

/// The deployment labels the logging payload carries.
pub fn deployment_labels(payload: &Value) -> Map<String, Value> {
    ["model_group", "model_id", "api_base", "custom_llm_provider"]
        .into_iter()
        .map(|name| (name.to_owned(), payload[name].clone()))
        .collect()
}

impl Prometheus {
    /// Records the attempt `input` ends, with the `readings` its host took of it.
    pub fn attempt_ended(
        &self,
        input: &HookInput,
        readings: HostReadings,
    ) -> Result<(), CallbackError> {
        let Some(payload) = input.fields.raw(Field::StandardLoggingPayload)? else {
            return Ok(());
        };
        let host = HostFacts {
            settings: readings.settings,
            deployment_labels: deployment_labels(payload),
            now: Some(Moment {
                us: readings.now_us,
                is_aware: false,
            }),
            gauge_metadata_labels: Some(readings.gauge_metadata_labels),
            timestamps: Some(readings.timestamps),
            provider_filter_reason: readings.provider_filter_reason,
            is_tool_error_answered_to_model: readings.is_tool_error_answered_to_model,
        };
        let Some((outcome, facts)) = AttemptFacts::read(input, host)? else {
            return Ok(());
        };
        let Some(event) = Event::of(outcome) else {
            return Ok(());
        };
        let is_cache_hit = facts.is_cache_hit.or_else(|| cache_hit(payload));
        self.run(&Attempt {
            event,
            facts: AttemptFacts {
                is_cache_hit,
                ..facts
            },
        })
        .map_err(CallbackError::from)
    }
}
