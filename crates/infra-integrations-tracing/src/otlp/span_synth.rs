//! Spans rebuilt after the fact from a usage event (design §8.19.4). The event's own trace
//! context ties the span to the request's trace, and its ids make the span ids stable, so a
//! redelivered event exports the same span again.

use std::borrow::Cow;

use jiff::Timestamp;
use litellm_domain::integrations::{EventBody, EventKind, IntegrationEvent};
use litellm_domain::usage::event::{ErrorClass, UsageEvent, UsageEventStatus};

use super::config::Mapper;
use super::span::{AttrValue, Span, SpanKind, SpanStatus};

const PROVIDER_CALL: &str = "provider.call";
const LEGACY_PROVIDER_CALL: &str = "raw_gen_ai_request";

#[derive(Debug, Clone, Copy)]
pub struct SynthOptions {
    pub mapper: Mapper,
    pub legacy_span_names: bool,
}

/// The usage event an integration event carries, `None` for a kind that holds none or a body
/// that is not one.
pub fn usage_of(event: &IntegrationEvent) -> Option<Cow<'_, UsageEvent>> {
    if !matches!(event.kind, EventKind::Usage | EventKind::UsageFailed) {
        return None;
    }
    match &event.body {
        EventBody::Usage(usage) => Some(Cow::Borrowed(usage.as_ref())),
        EventBody::Other(value) => serde_json::from_value(value.clone()).ok().map(Cow::Owned),
    }
}

fn nanos(at: Timestamp) -> u64 {
    u64::try_from(at.as_nanosecond()).unwrap_or(0)
}

fn non_zero<const N: usize>(mut id: [u8; N]) -> [u8; N] {
    if id.iter().all(|byte| *byte == 0)
        && let Some(last) = id.last_mut()
    {
        *last = 1;
    }
    id
}

pub(crate) fn error_class(error: &ErrorClass) -> &'static str {
    match error {
        ErrorClass::Upstream(class) => class.name(),
        ErrorClass::Cancelled => "cancelled",
    }
}

fn status_name(status: UsageEventStatus) -> &'static str {
    match status {
        UsageEventStatus::Settled => "settled",
        UsageEventStatus::Resolved => "resolved",
    }
}

pub fn synthesize(event: &IntegrationEvent, opts: &SynthOptions) -> Vec<Span> {
    let Some(usage) = usage_of(event) else {
        return Vec::new();
    };
    let ulid = usage.event_id.ulid().to_bytes();
    let (start, end) = match &usage.timeline {
        Some(timeline) => (nanos(timeline.dispatched), nanos(timeline.completed)),
        None => (nanos(usage.event_at), nanos(usage.event_at)),
    };
    let mut attributes = vec![
        (
            "litellm.event_id".to_owned(),
            AttrValue::Str(usage.event_id.to_string()),
        ),
        (
            "litellm.request_id".to_owned(),
            AttrValue::Str(usage.request_id.to_string()),
        ),
        (
            "litellm.attempt_index".to_owned(),
            AttrValue::Int(i64::from(usage.attempt_index)),
        ),
        (
            "litellm.status".to_owned(),
            AttrValue::Str(status_name(usage.status).to_owned()),
        ),
    ];
    if let Some(error) = &usage.error {
        attributes.push((
            "litellm.error.class".to_owned(),
            AttrValue::Str(error_class(error).to_owned()),
        ));
    }
    let name = if opts.legacy_span_names {
        LEGACY_PROVIDER_CALL
    } else {
        PROVIDER_CALL
    };
    vec![Span {
        trace_id: non_zero(usage.trace.map_or(ulid, |trace| trace.trace_id)),
        span_id: non_zero(half_of(ulid)),
        parent_span_id: usage.trace.map(|trace| trace.span_id),
        name: name.to_owned(),
        kind: SpanKind::Client,
        start_unix_nano: start,
        end_unix_nano: end,
        attributes,
        status: if usage.error.is_some() {
            SpanStatus::Error
        } else {
            SpanStatus::Unset
        },
    }]
}

fn half_of(ulid: [u8; 16]) -> [u8; 8] {
    let mut half = [0u8; 8];
    half.copy_from_slice(&ulid[8..]);
    half
}
