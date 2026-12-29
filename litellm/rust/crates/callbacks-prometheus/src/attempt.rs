//! An ended attempt as the Prometheus logger reads it: the contract fields its hook hands over
//! and what the host adds, in the shape Python's logging payload gives them.

use litellm_callbacks::{
    AttemptTiming, CallbackError, Cost, Deployment, GuardrailEntry, HookInput, InputSequenceLength,
    LoggedKeyIdentity, LoggedModelGroup, LoggedRequest, McpToolCall, MetadataKind, MetadataLabel,
    Moment as Stamp, Outcome, RateLimitState, Scalar, TypedField, UsageRecord, typed,
};
use litellm_python_compat::repr::float_repr;
use serde::Deserialize;
use serde_json::{Map, Number, Value};
use sha2::{Digest, Sha256};

use crate::{
    emit::{callback_error, raised},
    labels::Settings,
    wire::{NUMBER_KEY, opaque_marker},
};

/// A `datetime`, as microseconds since the epoch, and whether it carries a UTC offset.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
pub struct Moment {
    /// Microseconds since the Unix epoch, in UTC for an aware time.
    pub us: i64,
    /// Whether the time carries a UTC offset, which Python refuses to subtract a naive time from.
    #[serde(rename = "aware")]
    pub is_aware: bool,
}

/// The key's facts the virtual key metrics are labelled and set with.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct KeyFacts {
    /// The key's hash, which a raw `sk-` key is hashed into.
    pub(crate) hashed: Value,
    pub(crate) model_group: Value,
    pub(crate) remaining_requests: Value,
    pub(crate) remaining_tokens: Value,
}

/// One ended attempt's fields, read once from its hook and the host.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AttemptFacts {
    /// `kwargs["model"]`.
    pub model: Value,
    /// The key, team, user and org the payload's metadata logs.
    pub identity: Option<LoggedKeyIdentity>,
    /// The token counts the payload logs.
    pub usage: UsageRecord,
    /// The response cost and why it is zero, if it is.
    pub cost: Cost,
    /// The request's tags.
    pub tags: Option<Vec<Option<Scalar>>>,
    /// The guardrails that ran on the call.
    pub guardrails: Option<Vec<GuardrailEntry>>,
    /// The deployment the call went to.
    pub deployment: Deployment,
    /// The call's start, end, first token and queue times.
    pub timing: AttemptTiming,
    /// The key's and the deployment's remaining rate limits.
    pub rate_limits: RateLimitState,
    /// The client's address, user agent and service tier.
    pub request: LoggedRequest,
    /// The MCP tool the call ran, if any.
    pub mcp: Option<McpToolCall>,
    /// The model group the router chose.
    pub model_group: Option<LoggedModelGroup>,
    /// The custom metadata labels.
    pub metadata_labels: Vec<MetadataLabel>,
    /// The custom metadata labels of the gauges, `None` when they are the counters'.
    pub gauge_metadata_labels: Option<Vec<MetadataLabel>>,
    /// The prompt length bucket.
    pub input_sequence_length: Option<InputSequenceLength>,
    /// Whether the call streamed.
    pub is_stream: bool,
    /// Whether the response came from the cache, `None` when the cache was not asked.
    pub is_cache_hit: Option<bool>,
    /// The logger's settings.
    pub settings: Settings,
    /// The deployment labels as the logging payload spells them.
    pub deployment_labels: Map<String, Value>,
    /// The logger's clock, which stands in for an end time the call did not log.
    pub now: Option<Moment>,
    /// The host's reading of the times the latency is measured over, `None` to read the fields'.
    pub timestamps: Option<Timestamps>,
    /// The reason the provider's content filter blocked or cut short the response, `None` for a
    /// response it let through.
    pub provider_filter_reason: Option<String>,
    /// Whether the attempt failed with an MCP tool error the model was given as the tool's result,
    /// which counts as a tool call.
    pub is_tool_error_answered_to_model: bool,
}

/// `datetime.timestamp()` of the times a call's latency is measured over, `None` for a missing one.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct Timestamps {
    /// When the call started.
    pub start: Option<f64>,
    /// When the call ended.
    pub end: Option<f64>,
    /// When the provider was called.
    pub api_call_start: Option<f64>,
    /// When the first token arrived.
    pub completion_start: Option<f64>,
}

fn number_marker(text: String) -> Value {
    Value::Object(Map::from_iter([(
        NUMBER_KEY.to_owned(),
        Value::String(text),
    )]))
}

/// A contract scalar as the JSON form [`crate::wire`] reads, `None` for a missing one.
pub(crate) fn py(value: Option<&Scalar>) -> Value {
    match value {
        None => Value::Null,
        Some(Scalar::Bool(flag)) => Value::Bool(*flag),
        Some(Scalar::Int(number)) => i64::try_from(*number)
            .map(Value::from)
            .or_else(|_| u64::try_from(*number).map(Value::from))
            .unwrap_or_else(|_| number_marker(number.to_string())),
        Some(Scalar::Float(number)) => Number::from_f64(*number)
            .map_or_else(|| number_marker(float_repr(*number)), Value::Number),
        Some(Scalar::Text(text)) => Value::String(text.clone()),
        Some(Scalar::Stringified {
            text,
            integer: true,
            ..
        }) => number_marker(text.clone()),
        Some(Scalar::Stringified {
            text,
            truthy,
            type_name,
            ..
        }) => opaque_marker(text, *truthy, type_name),
    }
}

/// Whether the host refused `member` of a field, which Python reads as a raised lookup.
pub(crate) fn is_rejected(record: Option<&Vec<String>>, member: &str) -> bool {
    record.is_some_and(|names| names.iter().any(|name| name == member))
}

fn days_from_civil(year: i32, month: u8, day: u8) -> i64 {
    let year = i64::from(year) - i64::from(month <= 2);
    let era = year.div_euclid(400);
    let year_of_era = year - era * 400;
    let month = i64::from(month);
    let shifted = if month > 2 { month - 3 } else { month + 9 };
    let day_of_year = (153 * shifted + 2) / 5 + i64::from(day) - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

/// A contract time as a [`Moment`].
pub(crate) fn moment(stamp: Option<&Stamp>) -> Option<Moment> {
    let stamp = stamp?;
    let seconds = days_from_civil(stamp.year, stamp.month, stamp.day) * 86_400
        + i64::from(stamp.hour) * 3_600
        + i64::from(stamp.minute) * 60
        + i64::from(stamp.second)
        - i64::from(stamp.utc_offset_seconds.unwrap_or(0));
    Some(Moment {
        us: seconds * 1_000_000 + i64::from(stamp.microsecond),
        is_aware: stamp.utc_offset_seconds.is_some(),
    })
}

fn read<F: TypedField>(input: &HookInput) -> Result<Option<F::Value>, CallbackError> {
    match input.fields.raw(F::FIELD)? {
        None | Some(Value::Null) => Ok(None),
        Some(value) => F::Value::deserialize(value)
            .map(Some)
            .map_err(|error| callback_error(format!("prometheus attempt: {:?} {error}", F::FIELD))),
    }
}

fn label_pairs(labels: &[MetadataLabel]) -> Vec<(String, String)> {
    labels
        .iter()
        .map(|label| (label.name.clone(), label.value.clone()))
        .collect()
}

/// What the host knows of an attempt that no contract field carries: the logger's settings, the
/// deployment labels as the logging payload spells them, and the logger's own clock.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HostFacts {
    /// The logger's settings.
    pub settings: Settings,
    /// The deployment labels as the logging payload spells them.
    pub deployment_labels: Map<String, Value>,
    /// The logger's clock.
    pub now: Option<Moment>,
    /// The custom metadata labels of the gauges, when they are not the counters'. A gauge holds
    /// one value per series, so Python leaves the router's record of the request out of them.
    pub gauge_metadata_labels: Option<Vec<MetadataLabel>>,
    /// `timestamp()` of the call's times. A time without a UTC offset is in the host's local time,
    /// which only the host can place on the epoch.
    pub timestamps: Option<Timestamps>,
    /// The reason the provider's content filter blocked or cut short the response, `None` for a
    /// response it let through.
    pub provider_filter_reason: Option<String>,
    /// Whether the attempt failed with an MCP tool error the model was given as the tool's result,
    /// which counts as a tool call.
    pub is_tool_error_answered_to_model: bool,
}

impl AttemptFacts {
    /// The attempt `input` ends, `None` for a hook with no outcome.
    pub fn read(
        input: &HookInput,
        host: HostFacts,
    ) -> Result<Option<(Outcome, Self)>, CallbackError> {
        let Some(outcome) = read::<typed::Outcome>(input)? else {
            return Ok(None);
        };
        let call = input.call.as_ref();
        let facts = Self {
            model: input
                .fields
                .raw(litellm_callbacks::Field::Model)?
                .cloned()
                .unwrap_or_else(|| Value::from("")),
            identity: read::<typed::LoggedKeyIdentity>(input)?,
            usage: read::<typed::Usage>(input)?
                .and_then(|usage| usage.logged)
                .unwrap_or_default(),
            cost: read::<typed::Cost>(input)?.unwrap_or_default(),
            tags: read::<typed::RequestTags>(input)?,
            guardrails: read::<typed::GuardrailInfo>(input)?,
            deployment: read::<typed::Deployment>(input)?.unwrap_or_default(),
            timing: read::<typed::AttemptTiming>(input)?.unwrap_or_default(),
            rate_limits: read::<typed::RateLimitState>(input)?.unwrap_or_default(),
            request: read::<typed::LoggedRequest>(input)?.unwrap_or_default(),
            mcp: read::<typed::McpToolCall>(input)?,
            model_group: read::<typed::LoggedModelGroup>(input)?,
            metadata_labels: read::<typed::MetadataLabels>(input)?.unwrap_or_default(),
            input_sequence_length: read::<typed::InputSequenceLength>(input)?,
            is_stream: call.is_some_and(|call| call.kind.stream),
            is_cache_hit: call.and_then(|call| call.cache_hit),
            settings: host.settings,
            deployment_labels: host.deployment_labels,
            now: host.now,
            gauge_metadata_labels: host.gauge_metadata_labels,
            timestamps: host.timestamps,
            provider_filter_reason: host.provider_filter_reason,
            is_tool_error_answered_to_model: host.is_tool_error_answered_to_model,
        };
        Ok(Some((outcome, facts)))
    }

    /// The logger's settings.
    pub(crate) const fn settings(&self) -> &Settings {
        &self.settings
    }

    /// `usage.completion_tokens`.
    pub(crate) fn completion_tokens(&self) -> Value {
        py(self.usage.completion_tokens.as_ref())
    }

    /// The custom metadata labels as `(name, value)` pairs.
    pub(crate) fn custom_metadata_labels(&self) -> Vec<(String, String)> {
        label_pairs(&self.metadata_labels)
    }

    /// The custom metadata labels of a gauge as `(name, value)` pairs.
    pub(crate) fn gauge_custom_metadata_labels(&self) -> Vec<(String, String)> {
        label_pairs(
            self.gauge_metadata_labels
                .as_ref()
                .unwrap_or(&self.metadata_labels),
        )
    }

    /// The prompt length bucket, failing as Python did when it raised reading it.
    pub(crate) fn input_sequence_length(&self) -> Result<Option<String>, CallbackError> {
        match &self.input_sequence_length {
            Some(InputSequenceLength {
                error_type: Some(error_type),
                error_text,
                ..
            }) => Err(raised(
                error_type,
                error_text.as_deref().unwrap_or_default(),
            )),
            Some(length) => Ok(length.bucket.clone()),
            None => Ok(None),
        }
    }

    /// The times the latency is measured over, in seconds since the epoch.
    pub(crate) fn timestamps(&self) -> Timestamps {
        if let Some(timestamps) = self.timestamps {
            return timestamps;
        }
        #[allow(clippy::cast_precision_loss)]
        let seconds = |moment: Option<Moment>| moment.map(|at| at.us as f64 / 1_000_000.0);
        let (start, end) = self.latency_window();
        Timestamps {
            start: seconds(start),
            end: seconds(end),
            api_call_start: seconds(moment(self.timing.api_call_start.as_ref())),
            completion_start: seconds(moment(self.timing.completion_start.as_ref())),
        }
    }

    fn latency_window(&self) -> (Option<Moment>, Option<Moment>) {
        let timing = &self.timing;
        let end = if is_rejected(timing.rejected.as_ref(), "logged_end") {
            None
        } else {
            moment(timing.logged_end.as_ref()).or(self.now)
        };
        (moment(timing.logged_start.as_ref()), end)
    }

    /// The end user the series are labelled with, `None` unless the settings track end users.
    pub(crate) fn end_user_id(&self) -> Value {
        let settings = self.settings();
        if settings.disable_end_user_cost_tracking || !settings.end_user_prometheus_only {
            return Value::Null;
        }
        py(self
            .identity
            .as_ref()
            .and_then(|identity| identity.cost_tracking_end_user_id.as_ref()))
    }

    /// The key's facts, `None` when the metadata is no mapping or names no key.
    pub(crate) fn key(&self) -> Result<Option<KeyFacts>, CallbackError> {
        if let Some(LoggedModelGroup {
            error_type: Some(error_type),
            error_text,
            ..
        }) = &self.model_group
        {
            return Err(raised(
                error_type,
                error_text.as_deref().unwrap_or_default(),
            ));
        }
        let Some(identity) = self.identity.as_ref() else {
            return Ok(None);
        };
        if identity.metadata_kind != Some(MetadataKind::Mapping) {
            return Ok(None);
        }
        let hashed = match identity.key_hash.as_ref() {
            Some(Scalar::Text(key)) if key.starts_with("sk-") => {
                Value::from(format!("{:x}", Sha256::digest(key.as_bytes())))
            }
            other => py(other),
        };
        let state = &self.rate_limits;
        let model_group = self.model_group.as_ref().map_or_else(
            || state.key_model_group.as_ref(),
            |group| group.value.as_ref(),
        );
        Ok(Some(KeyFacts {
            hashed,
            model_group: py(model_group),
            remaining_requests: py(state.key_remaining_requests.as_ref()),
            remaining_tokens: py(state.key_remaining_tokens.as_ref()),
        }))
    }

    /// The request's tags, failing as iterating `None` does when the payload has none.
    pub(crate) fn tag_values(&self) -> Result<Vec<Value>, CallbackError> {
        self.tags
            .as_ref()
            .map(|tags| tags.iter().map(|tag| py(tag.as_ref())).collect())
            .ok_or_else(|| callback_error("TypeError: 'NoneType' object is not iterable"))
    }

    /// The rate limit response header `name`.
    pub(crate) fn limiter_header(&self, name: &str) -> Option<&Scalar> {
        self.rate_limits.limiter_headers.as_ref()?.get(name)
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    fn stringified_scalar(text: &str, truthy: bool, integer: bool, type_name: &str) -> Scalar {
        Scalar::Stringified {
            text: text.to_owned(),
            truthy,
            hashable: true,
            integer,
            type_name: type_name.to_owned(),
            hash_error: None,
        }
    }

    #[rstest]
    #[case::small_int(Scalar::Int(-3), json!(-3))]
    #[case::unsigned(Scalar::Int(i128::from(u64::MAX)), json!(u64::MAX))]
    #[case::big_int(Scalar::Int(10_i128.pow(20)), json!({"$num": "100000000000000000000"}))]
    #[case::float(Scalar::Float(1.5), json!(1.5))]
    #[case::nan(Scalar::Float(f64::NAN), json!({"$num": "nan"}))]
    #[case::negative_infinity(Scalar::Float(f64::NEG_INFINITY), json!({"$num": "-inf"}))]
    #[case::flag(Scalar::Bool(true), json!(true))]
    #[case::text(Scalar::Text("x".to_owned()), json!("x"))]
    #[case::stringified(stringified_scalar("['a']", true, false, "list"), json!({"$py": "['a']", "$type": "list"}))]
    #[case::huge_int(stringified_scalar(&"1".repeat(50), true, true, "int"), json!({"$num": "1".repeat(50)}))]
    #[case::falsy_stringified(stringified_scalar("[]", false, false, "list"), json!({"$py": "[]", "$truthy": false, "$type": "list"}))]
    #[case::object(stringified_scalar("<obj>", true, false, "Opaque"), json!({"$py": "<obj>", "$type": "Opaque"}))]
    fn a_scalar_becomes_the_value_python_formats(#[case] scalar: Scalar, #[case] expected: Value) {
        assert_eq!(py(Some(&scalar)), expected);
    }

    #[rstest]
    #[case::naive_epoch((1970, 1, 1), (0, 0), None, 0, false)]
    #[case::naive((2026, 11, 13), (9, 0), None, 1_794_560_400_000_007, false)]
    #[case::aware_shifted((2026, 11, 13), (14, 0), Some(18_000), 1_794_560_400_000_007, true)]
    #[case::leap_day((2024, 2, 29), (0, 0), Some(0), 1_709_164_800_000_007, true)]
    #[case::before_epoch((1969, 12, 31), (23, 59), None, -60_000_000 + 7, false)]
    fn a_moment_is_microseconds_since_the_epoch_python_subtracts(
        #[case] (year, month, day): (i32, u8, u8),
        #[case] (hour, minute): (u8, u8),
        #[case] offset: Option<i32>,
        #[case] us: i64,
        #[case] aware: bool,
    ) {
        let stamp = Stamp {
            year,
            month,
            day,
            hour,
            minute,
            second: 0,
            microsecond: if us == 0 { 0 } else { 7 },
            utc_offset_seconds: offset,
        };
        assert_eq!(
            moment(Some(&stamp)),
            Some(Moment {
                us,
                is_aware: aware
            })
        );
    }

    const NOW: Moment = Moment {
        us: 42,
        is_aware: false,
    };

    fn ended(logged_end: Option<Stamp>, rejected: &[&str]) -> AttemptFacts {
        AttemptFacts {
            timing: AttemptTiming {
                logged_end,
                rejected: (!rejected.is_empty())
                    .then(|| rejected.iter().map(|name| (*name).to_owned()).collect()),
                ..AttemptTiming::default()
            },
            now: Some(NOW),
            ..AttemptFacts::default()
        }
    }

    #[rstest]
    #[case::logged_end(
        Some(Stamp { year: 2026, month: 11, day: 13, hour: 9, minute: 0, second: 0, microsecond: 0, utc_offset_seconds: None }),
        &[],
        Some(Moment { us: 1_794_560_400_000_000, is_aware: false }),
    )]
    #[case::clock_when_no_logged_end(None, &[], Some(NOW))]
    #[case::nothing_when_logged_end_was_rejected(None, &["logged_end"], None)]
    fn the_latency_window_ends_at_the_logged_end_or_the_clock(
        #[case] logged_end: Option<Stamp>,
        #[case] rejected: &[&str],
        #[case] end: Option<Moment>,
    ) {
        assert_eq!(ended(logged_end, rejected).latency_window().1, end);
    }
}
