//! What the REST tracing drivers read from a usage event: one value holding the fields every
//! vendor's trace record is built from, and the deterministic identifiers and sampling that make
//! a redelivered event produce the same record again.

use jiff::Timestamp;
use litellm_domain::ids::EventId;
use litellm_domain::integrations::IntegrationEvent;
use litellm_domain::usage::detail::{EndpointFamily, UsageDetail};
use litellm_domain::usage::event::UsageEvent;
use rust_decimal::Decimal;
use rust_decimal::prelude::ToPrimitive;
use serde_json::{Number, Value, json};
use sha2::{Digest, Sha256};
use uuid::{Builder, Variant, Version};

use crate::otlp::span_synth::{error_class, usage_of};

#[derive(Debug, Clone)]
pub struct Run {
    pub event_id: EventId,
    pub request_id: String,
    pub embedding: bool,
    pub error_class: Option<&'static str>,
    pub provider: String,
    pub model: String,
    pub start: Timestamp,
    pub end: Timestamp,
    pub first_token: Option<Timestamp>,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cost: Decimal,
    pub session_id: Option<String>,
    pub tags: Vec<String>,
    pub end_user: Option<String>,
    pub messages: Option<Value>,
    pub response: Option<Value>,
}

fn labels(usage: &UsageEvent) -> (String, String, bool) {
    match &usage.detail {
        UsageDetail::Llm {
            provider,
            captured_model,
            served_group,
            ..
        } => (
            provider.clone(),
            captured_model
                .clone()
                .unwrap_or_else(|| served_group.to_string()),
            false,
        ),
        UsageDetail::Service {
            provider, family, ..
        } => (
            provider.clone(),
            serde_json::to_value(family)
                .ok()
                .and_then(|name| name.as_str().map(str::to_owned))
                .unwrap_or_default(),
            *family == EndpointFamily::Embeddings,
        ),
        UsageDetail::Operation { provider, .. } => (
            provider.clone().unwrap_or_default(),
            "operation".to_owned(),
            false,
        ),
        UsageDetail::Tool { .. } => (String::new(), "tool".to_owned(), false),
        UsageDetail::Storage { .. } => (String::new(), "storage".to_owned(), false),
    }
}

impl Run {
    /// The run an integration event describes, `None` when its body is not a usage event.
    pub fn of(event: &IntegrationEvent) -> Option<Run> {
        let usage = usage_of(event)?;
        let (provider, model, embedding) = labels(&usage);
        let (start, end, first_token) = match &usage.timeline {
            Some(timeline) => (
                timeline.dispatched,
                timeline.completed,
                timeline.first_token,
            ),
            None => (usage.event_at, usage.event_at, None),
        };
        let metered = usage.detail.usage();
        Some(Run {
            event_id: usage.event_id,
            request_id: usage.request_id.to_string(),
            embedding,
            error_class: usage.error.as_ref().map(error_class),
            provider,
            model,
            start,
            end,
            first_token,
            prompt_tokens: metered.map_or(0, |m| m.prompt_total().unwrap_or(u64::MAX)),
            completion_tokens: metered
                .map_or(0, |m| m.output_text.saturating_add(m.output_reasoning)),
            cost: usage.cost.amount(),
            session_id: usage.session_id.clone(),
            tags: usage.tags.clone(),
            end_user: usage.end_user.map(|id| id.to_string()),
            messages: event.content.as_ref().map(|c| c.messages.clone()),
            response: event.content.as_ref().map(|c| c.response.clone()),
        })
    }

    pub fn total_tokens(&self) -> u64 {
        self.prompt_tokens.saturating_add(self.completion_tokens)
    }

    pub fn latency_seconds(&self) -> f64 {
        self.end.duration_since(self.start).as_secs_f64()
    }

    pub fn time_to_first_token_seconds(&self) -> Option<f64> {
        self.first_token
            .map(|first| first.duration_since(self.start).as_secs_f64())
    }

    pub fn cost_number(&self) -> Value {
        self.cost
            .to_f64()
            .and_then(Number::from_f64)
            .map_or(Value::Null, Value::Number)
    }

    /// A UUIDv7 that depends only on the event and `purpose`, so a redelivered event carries
    /// the same identifier, and different purposes (run, trace, span) never collide. The time
    /// prefix is the event's own.
    pub fn uuid7(&self, purpose: &str) -> String {
        let ulid = self.event_id.ulid().to_bytes();
        let digest = self.digest(purpose);
        let mut bytes = [0u8; 16];
        for (slot, byte) in bytes
            .iter_mut()
            .zip(ulid.iter().take(6).chain(digest.iter()))
        {
            *slot = *byte;
        }
        Builder::from_bytes(bytes)
            .with_version(Version::SortRand)
            .with_variant(Variant::RFC4122)
            .into_uuid()
            .to_string()
    }

    /// The trace id as the 32 lower-case hex digits Datadog reads.
    pub fn hex128(&self, purpose: &str) -> String {
        self.uuid7(purpose).replace('-', "")
    }

    /// A non-zero 64-bit id that depends only on the event and `purpose`.
    pub fn id64(&self, purpose: &str) -> u64 {
        self.digest(purpose)
            .first_chunk::<8>()
            .map_or(1, |head| u64::from_be_bytes(*head))
            .max(1)
    }

    pub fn start_nanos(&self) -> i64 {
        i64::try_from(self.start.as_nanosecond()).unwrap_or(i64::MAX)
    }

    pub fn duration_nanos(&self) -> i64 {
        i64::try_from(self.end.duration_since(self.start).as_nanos())
            .unwrap_or(0)
            .max(0)
    }

    pub fn start_iso(&self) -> String {
        iso_millis(self.start)
    }

    pub fn end_iso(&self) -> String {
        iso_millis(self.end)
    }

    /// The request's chat messages as `{role, content}` pairs with text content, none when the
    /// event carries no content.
    pub fn input_messages(&self) -> Vec<Value> {
        self.messages.as_ref().map_or_else(Vec::new, chat_messages)
    }

    /// The assistant messages of the response, none when the event carries no content.
    pub fn output_messages(&self) -> Vec<Value> {
        let chosen: Vec<Value> = self
            .response
            .as_ref()
            .and_then(|response| response.get("choices")?.as_array())
            .into_iter()
            .flatten()
            .filter_map(|choice| choice.get("message").cloned())
            .collect();
        chat_messages(&Value::Array(chosen))
    }

    /// The text of the first answer: the response itself when it is a string, otherwise the
    /// content of its first choice.
    pub fn reply_text(&self) -> Option<String> {
        match self.response.as_ref()? {
            Value::String(text) => Some(text.clone()),
            other => other
                .pointer("/choices/0/message/content")?
                .as_str()
                .map(str::to_owned),
        }
    }

    pub fn last_user_text(&self) -> Option<String> {
        self.input_messages()
            .iter()
            .rev()
            .find(|message| message.get("role").and_then(Value::as_str) == Some("user"))
            .and_then(|message| message.get("content")?.as_str().map(str::to_owned))
    }

    fn digest(&self, purpose: &str) -> [u8; 32] {
        Sha256::new()
            .chain_update(purpose.as_bytes())
            .chain_update([0])
            .chain_update(self.event_id.ulid().to_bytes())
            .finalize()
            .into()
    }
}

/// Whether the event is inside a sampling `rate` between 0 and 1. The answer depends only on
/// the event id, so a redelivery is sampled the same way.
pub fn sampled(event_id: EventId, rate: f64) -> bool {
    if rate >= 1.0 {
        return true;
    }
    if rate <= 0.0 {
        return false;
    }
    let digest = Sha256::digest(event_id.ulid().to_bytes());
    let Some(head) = digest.first_chunk::<8>() else {
        return false;
    };
    let fraction = u64::from_be_bytes(*head) as f64 / 2f64.powi(64);
    fraction < rate
}

/// `20261101T000000123456Z`, the timestamp prefix of a LangSmith dotted order.
pub fn compact_micros(at: Timestamp) -> String {
    let datetime = at.to_zoned(jiff::tz::TimeZone::UTC).datetime();
    format!(
        "{:04}{:02}{:02}T{:02}{:02}{:02}{:06}Z",
        datetime.year(),
        datetime.month(),
        datetime.day(),
        datetime.hour(),
        datetime.minute(),
        datetime.second(),
        datetime.subsec_nanosecond() / 1000,
    )
}

/// `{role, content}` pairs of the messages with a role, content that is not text kept as its json
/// text.
fn chat_messages(value: &Value) -> Vec<Value> {
    value
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|message| {
            let role = message.get("role")?.as_str()?;
            let content = match message.get("content")? {
                Value::String(text) => text.clone(),
                other => other.to_string(),
            };
            Some(json!({ "role": role, "content": content }))
        })
        .collect()
}

/// `2026-11-01T00:00:00.200Z`, the millisecond form Confident AI reads.
pub fn iso_millis(at: Timestamp) -> String {
    let datetime = at.to_zoned(jiff::tz::TimeZone::UTC).datetime();
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:03}Z",
        datetime.year(),
        datetime.month(),
        datetime.day(),
        datetime.hour(),
        datetime.minute(),
        datetime.second(),
        datetime.subsec_nanosecond() / 1_000_000,
    )
}
