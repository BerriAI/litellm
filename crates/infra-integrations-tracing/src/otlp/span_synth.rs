//! Spans rebuilt after the fact from a usage event (design §8.19.4). The event's own trace
//! context ties the spans to the request's trace and the event's ids make the span ids stable,
//! so a redelivered event exports the same spans again. An event is one attempt: it yields
//! the attempt and its provider call, the first attempt also the admission, and only the final
//! event of a request the `request` root, whose id depends on the request alone so every
//! attempt of one request hangs under the same root.

use std::borrow::Cow;

use jiff::Timestamp;
use litellm_domain::billing::{AttachedRole, OperationRole, Slot};
use litellm_domain::integrations::{EventBody, EventKind, IntegrationEvent};
use litellm_domain::resource::ResourceRef;
use litellm_domain::usage::event::{
    ErrorClass, RequestEnd, Timeline, UsageEvent, UsageEventStatus,
};
use sha2::{Digest, Sha256};

use super::config::Mapper;
use super::mapper;
use super::span::{AttrValue, Span, SpanKind, SpanStatus};
use crate::rest::run::Run;

const REQUEST: &str = "request";
const ADMISSION: &str = "admission";
const ATTEMPT: &str = "router.attempt";
const PROVIDER_CALL: &str = "provider.call";
const GUARDRAIL: &str = "guardrail";
const LEGACY_REQUEST: &str = "Received Proxy Server Request";
const LEGACY_ATTEMPT: &str = "litellm_request";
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

/// Whether the body of a consumed event is the one its kind carries.
pub fn readable(event: &IntegrationEvent) -> bool {
    match event.kind {
        EventKind::RequestEnd => request_end_of(event).is_some(),
        _ => usage_of(event).is_some(),
    }
}

fn request_end_of(event: &IntegrationEvent) -> Option<RequestEnd> {
    match &event.body {
        EventBody::Other(value) => serde_json::from_value(value.clone()).ok(),
        EventBody::Usage(_) => None,
    }
}

/// The `request` root span of a request whose attempts all failed upstream, closed by the event
/// written where the retries ended. Its id and parent are those the final attempt's event would
/// give the root, so the attempt spans of the request hang under it.
fn request_end_spans(end: &RequestEnd, opts: &SynthOptions) -> Vec<Span> {
    let request = end
        .parent_request_id
        .unwrap_or(end.request_id)
        .ulid()
        .to_bytes();
    vec![Span {
        trace_id: non_zero(end.trace.map_or(request, |trace| trace.trace_id)),
        span_id: derived("request", request),
        parent_span_id: end.trace.map(|trace| trace.span_id),
        name: if opts.legacy_span_names {
            LEGACY_REQUEST
        } else {
            REQUEST
        }
        .to_owned(),
        kind: SpanKind::Server,
        start_unix_nano: nanos(end.received),
        end_unix_nano: nanos(end.completed),
        attributes: vec![(
            "litellm.request_id".to_owned(),
            text(end.request_id.to_string()),
        )],
        status: SpanStatus::Error,
    }]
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

fn derived<const N: usize>(purpose: &str, key: [u8; 16]) -> [u8; N] {
    let digest = Sha256::new()
        .chain_update(purpose.as_bytes())
        .chain_update([0])
        .chain_update(key)
        .finalize();
    let mut id = [0u8; N];
    for (slot, byte) in id.iter_mut().zip(digest.iter()) {
        *slot = *byte;
    }
    non_zero(id)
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

fn text(value: String) -> AttrValue {
    AttrValue::Str(value)
}

struct Ids {
    trace: [u8; 16],
    root: [u8; 8],
    client: Option<[u8; 8]>,
    event: [u8; 16],
}

impl Ids {
    fn of(usage: &UsageEvent) -> Ids {
        let request = usage
            .parent_request_id
            .unwrap_or(usage.request_id)
            .ulid()
            .to_bytes();
        Ids {
            trace: non_zero(usage.trace.map_or(request, |trace| trace.trace_id)),
            root: derived("request", request),
            client: usage.trace.map(|trace| trace.span_id),
            event: usage.event_id.ulid().to_bytes(),
        }
    }

    fn span(&self, purpose: &str) -> [u8; 8] {
        derived(purpose, self.event)
    }
}

fn is_final(usage: &UsageEvent) -> bool {
    usage.role == OperationRole::Primary
        && usage.slot == Slot::PRIMARY
        && usage.part_index == 0
        && !matches!(usage.error, Some(ErrorClass::Upstream(_)))
}

fn is_first_admission(usage: &UsageEvent) -> bool {
    usage.role == OperationRole::Primary
        && usage.slot == Slot::PRIMARY
        && usage.part_index == 0
        && usage.attempt_index == 0
}

fn status_of(usage: &UsageEvent) -> SpanStatus {
    if usage.error.is_some() {
        SpanStatus::Error
    } else {
        SpanStatus::Unset
    }
}

fn event_attributes(usage: &UsageEvent) -> Vec<(String, AttrValue)> {
    let mut attributes = vec![
        (
            "litellm.event_id".to_owned(),
            text(usage.event_id.to_string()),
        ),
        (
            "litellm.request_id".to_owned(),
            text(usage.request_id.to_string()),
        ),
        (
            "litellm.attempt_index".to_owned(),
            AttrValue::Int(i64::from(usage.attempt_index)),
        ),
        (
            "litellm.status".to_owned(),
            text(status_name(usage.status).to_owned()),
        ),
    ];
    if let Some(error) = &usage.error {
        attributes.push((
            "litellm.error.class".to_owned(),
            text(error_class(error).to_owned()),
        ));
    }
    attributes
}

fn guardrail_id(usage: &UsageEvent) -> Option<(AttachedRole, String)> {
    match (usage.role, &usage.resource) {
        (
            OperationRole::Attached(
                role @ (AttachedRole::GuardrailPre
                | AttachedRole::GuardrailDuring
                | AttachedRole::GuardrailPost
                | AttachedRole::GuardrailLogging),
            ),
            ResourceRef::Guardrail(id),
        ) => Some((role, id.to_string())),
        _ => None,
    }
}

fn bounds(usage: &UsageEvent) -> (u64, u64) {
    match &usage.timeline {
        Some(timeline) => (nanos(timeline.dispatched), nanos(timeline.completed)),
        None => (nanos(usage.event_at), nanos(usage.event_at)),
    }
}

struct Frame<'a> {
    usage: &'a UsageEvent,
    ids: Ids,
    legacy: bool,
}

impl Frame<'_> {
    fn span(&self, name: &str, id: [u8; 8], parent: Option<[u8; 8]>, kind: SpanKind) -> Span {
        Span {
            trace_id: self.ids.trace,
            span_id: id,
            parent_span_id: parent,
            name: name.to_owned(),
            kind,
            start_unix_nano: 0,
            end_unix_nano: 0,
            attributes: Vec::new(),
            status: SpanStatus::Unset,
        }
    }

    fn timed(mut span: Span, from: Timestamp, to: Timestamp) -> Span {
        span.start_unix_nano = nanos(from);
        span.end_unix_nano = nanos(to);
        span
    }

    fn named(&self, current: &'static str, legacy: &'static str) -> &'static str {
        if self.legacy { legacy } else { current }
    }

    fn root(&self, timeline: &Timeline) -> Span {
        let mut span = Self::timed(
            self.span(
                self.named(REQUEST, LEGACY_REQUEST),
                self.ids.root,
                self.ids.client,
                SpanKind::Server,
            ),
            timeline.received,
            timeline.completed,
        );
        span.attributes = vec![(
            "litellm.request_id".to_owned(),
            text(self.usage.request_id.to_string()),
        )];
        span.status = status_of(self.usage);
        span
    }

    fn admission(&self, timeline: &Timeline) -> Span {
        let mut span = Self::timed(
            self.span(
                ADMISSION,
                self.ids.span(ADMISSION),
                Some(self.ids.root),
                SpanKind::Internal,
            ),
            timeline.received,
            timeline.admitted,
        );
        span.attributes = vec![(
            "litellm.request_id".to_owned(),
            text(self.usage.request_id.to_string()),
        )];
        span
    }

    fn attempt(&self, timeline: &Timeline) -> Span {
        let mut span = Self::timed(
            self.span(
                self.named(ATTEMPT, LEGACY_ATTEMPT),
                self.ids.span(ATTEMPT),
                Some(self.ids.root),
                SpanKind::Internal,
            ),
            timeline.admitted,
            timeline.completed,
        );
        span.attributes = event_attributes(self.usage);
        span.status = status_of(self.usage);
        span
    }

    fn provider_call(
        &self,
        parent: Option<[u8; 8]>,
        mapper: Mapper,
        run: &Run,
        window: (u64, u64),
    ) -> Span {
        let mut span = self.span(
            self.named(PROVIDER_CALL, LEGACY_PROVIDER_CALL),
            self.ids.span(PROVIDER_CALL),
            parent,
            SpanKind::Client,
        );
        span.start_unix_nano = window.0;
        span.end_unix_nano = window.1;
        span.attributes = event_attributes(self.usage);
        for (key, value) in mapper::attributes(mapper, self.usage, run) {
            match span.attributes.iter_mut().find(|(own, _)| *own == key) {
                Some(slot) => slot.1 = value,
                None => span.attributes.push((key, value)),
            }
        }
        span.status = status_of(self.usage);
        span
    }

    fn guardrail(&self, role: AttachedRole, id: String, window: (u64, u64)) -> Span {
        let mut span = self.span(
            GUARDRAIL,
            self.ids.span(GUARDRAIL),
            Some(self.ids.root),
            SpanKind::Internal,
        );
        span.start_unix_nano = window.0;
        span.end_unix_nano = window.1;
        span.attributes = event_attributes(self.usage);
        span.attributes
            .push(("litellm.guardrail.id".to_owned(), text(id)));
        span.attributes.push((
            "litellm.guardrail.mode".to_owned(),
            text(role.name().to_owned()),
        ));
        span.status = status_of(self.usage);
        span
    }
}

/// The spans of one usage event, none for a price adjustment (it corrects a cost, the call it
/// belongs to was exported by its own event) and none for a body that is no usage event.
pub fn synthesize(event: &IntegrationEvent, opts: &SynthOptions) -> Vec<Span> {
    if event.kind == EventKind::RequestEnd {
        return request_end_of(event).map_or_else(Vec::new, |end| request_end_spans(&end, opts));
    }
    let Some(usage) = usage_of(event) else {
        return Vec::new();
    };
    if usage.adjusts_event_id.is_some() {
        return Vec::new();
    }
    let Some(run) = Run::of(event) else {
        return Vec::new();
    };
    let frame = Frame {
        ids: Ids::of(&usage),
        usage: &usage,
        legacy: opts.legacy_span_names,
    };
    let window = bounds(&usage);
    if let Some((role, id)) = guardrail_id(&usage) {
        return vec![frame.guardrail(role, id, window)];
    }
    let Some(timeline) = usage.timeline else {
        return vec![frame.provider_call(frame.ids.client, opts.mapper, &run, window)];
    };
    let mut spans = Vec::new();
    if is_final(&usage) {
        spans.push(frame.root(&timeline));
    }
    if is_first_admission(&usage) {
        spans.push(frame.admission(&timeline));
    }
    let parent = if usage.role == OperationRole::Primary {
        let attempt = frame.attempt(&timeline);
        let id = attempt.span_id;
        spans.push(attempt);
        id
    } else {
        frame.ids.root
    };
    spans.push(frame.provider_call(Some(parent), opts.mapper, &run, window));
    spans
}
