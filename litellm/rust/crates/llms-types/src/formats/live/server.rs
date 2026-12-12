//! The provider frames that meter a Live session, reduced to the fields billing reads

use serde_json::{Map, Value};
use serde_with::{DefaultOnError, serde_as};

use super::client::frame_type;

/// A provider frame that billing reads. Every other provider frame is relayed without being decoded
#[serde_as]
#[macro_rules_attribute::apply(crate::wire_type)]
#[serde(tag = "type")]
pub enum MeteredEvent {
    #[serde(rename = "session.started")]
    SessionStarted {
        #[serde_as(deserialize_as = "DefaultOnError")]
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session: Option<StartedSession>,
    },
    /// The provider's running total of billed session time
    #[serde(rename = "session.usage.updated")]
    UsageUpdated {
        #[serde_as(deserialize_as = "DefaultOnError")]
        #[serde(default, skip_serializing_if = "Option::is_none")]
        usage: Option<SessionUsage>,
    },
    /// The last frame of a session, with its final billed time
    #[serde(rename = "session.closed")]
    SessionClosed {
        #[serde_as(deserialize_as = "DefaultOnError")]
        #[serde(default, skip_serializing_if = "Option::is_none")]
        usage: Option<SessionUsage>,
    },
    /// A response the session delegated to another model, once it finished
    #[serde(rename = "response.event")]
    Response { event: FinishedResponse },
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct StartedSession {
    pub model: String,
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct SessionUsage {
    pub seconds: f64,
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub struct FinishedResponse {
    #[serde(rename = "type")]
    pub status: ResponseStatus,
    pub response: ResponseSummary,
}

#[macro_rules_attribute::apply(crate::wire_type)]
pub enum ResponseStatus {
    #[serde(rename = "response.completed")]
    Completed,
    #[serde(rename = "response.incomplete")]
    Incomplete,
    #[serde(rename = "response.failed")]
    Failed,
}

/// The delegated response's identity and usage. `usage` is the delegated model's own usage object, kept as the
/// provider sent it for that model's pricing
#[serde_as]
#[macro_rules_attribute::apply(crate::wire_type)]
pub struct ResponseSummary {
    pub id: String,
    #[serde_as(deserialize_as = "DefaultOnError")]
    #[serde(default)]
    pub model: Option<String>,
    #[serde_as(deserialize_as = "DefaultOnError")]
    #[serde(default)]
    pub usage: Option<Map<String, Value>>,
}

impl MeteredEvent {
    /// Reads a provider frame. Only the four metered frame types are decoded past their `type`
    pub fn read(text: &str) -> Option<Self> {
        match frame_type(text)?.as_ref() {
            "session.started" | "session.usage.updated" | "session.closed" | "response.event" => {
                serde_json::from_str(text).ok()
            }
            _ => None,
        }
    }

    /// Seconds a `session.usage.updated` or `session.closed` frame reported
    pub fn seconds(&self) -> Option<f64> {
        match self {
            Self::UsageUpdated { usage } | Self::SessionClosed { usage } => {
                usage.as_ref().map(|usage| usage.seconds)
            }
            Self::SessionStarted { .. } | Self::Response { .. } => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    #[rstest]
    #[case::started_with_model(
        r#"{"type":"session.started","session":{"model":"gpt-live-1","voice":"marin"},"event_id":"e"}"#,
        json!({"type": "session.started", "session": {"model": "gpt-live-1"}})
    )]
    #[case::started_model_not_a_string(
        r#"{"type":"session.started","session":{"model":7}}"#,
        json!({"type": "session.started"})
    )]
    #[case::usage(
        r#"{"type":"session.usage.updated","usage":{"seconds":12,"audio":{}}}"#,
        json!({"type": "session.usage.updated", "usage": {"seconds": 12.0}})
    )]
    #[case::usage_seconds_not_a_number(
        r#"{"type":"session.usage.updated","usage":{"seconds":true}}"#,
        json!({"type": "session.usage.updated"})
    )]
    #[case::closed(
        r#"{"type":"session.closed","usage":{"seconds":3.5}}"#,
        json!({"type": "session.closed", "usage": {"seconds": 3.5}})
    )]
    #[case::closed_without_usage(r#"{"type":"session.closed"}"#, json!({"type": "session.closed"}))]
    #[case::finished_response(
        r#"{"type":"response.event","event":{"type":"response.completed","response":{"id":"r1","model":"gpt-5","usage":{"input_tokens":3},"output":[]}}}"#,
        json!({"type": "response.event", "event": {"type": "response.completed", "response": {"id": "r1", "model": "gpt-5", "usage": {"input_tokens": 3}}}})
    )]
    #[case::finished_response_without_usage(
        r#"{"type":"response.event","event":{"type":"response.failed","response":{"id":"r1","usage":"none"}}}"#,
        json!({"type": "response.event", "event": {"type": "response.failed", "response": {"id": "r1", "model": null, "usage": null}}})
    )]
    fn a_metered_frame_keeps_only_what_billing_reads(#[case] text: &str, #[case] metered: Value) {
        let event = MeteredEvent::read(text).expect("a metered frame");
        assert_eq!(serde_json::to_value(event).expect("serializes"), metered);
    }

    #[rstest]
    #[case::audio(r#"{"type":"output_audio.delta","delta":"AAAA"}"#)]
    #[case::unfinished_response(
        r#"{"type":"response.event","event":{"type":"response.created","response":{"id":"r1"}}}"#
    )]
    #[case::response_without_id(
        r#"{"type":"response.event","event":{"type":"response.completed","response":{"model":"m"}}}"#
    )]
    #[case::no_type(r#"{"session":{"model":"m"}}"#)]
    #[case::not_json("session.closed")]
    fn other_frames_are_not_metered(#[case] text: &str) {
        assert_eq!(MeteredEvent::read(text), None);
    }

    #[rstest]
    #[case::usage(r#"{"type":"session.usage.updated","usage":{"seconds":4}}"#, Some(4.0))]
    #[case::closed(r#"{"type":"session.closed","usage":{"seconds":9.25}}"#, Some(9.25))]
    #[case::closed_without_usage(r#"{"type":"session.closed"}"#, None)]
    #[case::started(r#"{"type":"session.started"}"#, None)]
    fn usage_frames_report_their_seconds(#[case] text: &str, #[case] seconds: Option<f64>) {
        assert_eq!(
            MeteredEvent::read(text).and_then(|event| event.seconds()),
            seconds
        );
    }
}
