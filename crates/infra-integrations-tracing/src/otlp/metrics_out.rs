//! OTLP metrics of a tenant's own usage (design §8.19.7): delta sums per usage event, with the
//! team, key and user as attributes because they go only to the backend that tenant named. A
//! delta sum is not idempotent, so the metrics follow the spans in a delivery: a failed span
//! post repeats nothing that counts, and only a crash after the destination accepted the metrics
//! and before the cursor moves can count a batch twice.

use litellm_domain::integrations::IntegrationEvent;
use litellm_domain::usage::detail::UsageDetail;
use litellm_domain::usage::event::UsageEvent;
use rust_decimal::prelude::ToPrimitive;

use super::span::AttrValue;
use super::span_synth::{error_class, usage_of};
use crate::rest::run::Run;

pub const CALLS: &str = "litellm.calls";
pub const TOKENS: &str = "litellm.tokens";
pub const COST: &str = "litellm.cost";
pub const TOKEN_TYPE: &str = "gen_ai.token.type";

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PointValue {
    Int(i64),
    Double(f64),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Point {
    pub name: &'static str,
    pub unit: &'static str,
    pub start_unix_nano: u64,
    pub end_unix_nano: u64,
    pub value: PointValue,
    pub attributes: Vec<(String, AttrValue)>,
}

fn nanos(at: jiff::Timestamp) -> u64 {
    u64::try_from(at.as_nanosecond()).unwrap_or(0)
}

fn attributes(usage: &UsageEvent, run: &Run) -> Vec<(String, AttrValue)> {
    let mut attributes = Vec::new();
    if let UsageDetail::Llm {
        requested_group, ..
    } = &usage.detail
    {
        attributes.push((
            "gen_ai.request.model".to_owned(),
            AttrValue::Str(requested_group.to_string()),
        ));
    }
    if !run.provider.is_empty() {
        attributes.push((
            "gen_ai.system".to_owned(),
            AttrValue::Str(run.provider.clone()),
        ));
    }
    attributes.push((
        "litellm.status".to_owned(),
        AttrValue::Str(if usage.error.is_some() { "error" } else { "ok" }.to_owned()),
    ));
    if let Some(error) = &usage.error {
        attributes.push((
            "litellm.error.class".to_owned(),
            AttrValue::Str(error_class(error).to_owned()),
        ));
    }
    attributes.push((
        "litellm.team_id".to_owned(),
        AttrValue::Str(usage.team.to_string()),
    ));
    for (name, id) in [
        ("litellm.key_id", usage.key.map(|id| id.to_string())),
        ("litellm.user_id", usage.user.map(|id| id.to_string())),
        (
            "litellm.end_user_id",
            usage.end_user.map(|id| id.to_string()),
        ),
    ] {
        if let Some(id) = id {
            attributes.push((name.to_owned(), AttrValue::Str(id)));
        }
    }
    attributes
}

/// The data points of one usage event, none for a price adjustment (it carries the full new
/// cost of a call counted by its own event) and none for a body that is no usage event.
pub fn points(event: &IntegrationEvent) -> Vec<Point> {
    let Some(usage) = usage_of(event) else {
        return Vec::new();
    };
    if usage.adjusts_event_id.is_some() {
        return Vec::new();
    }
    let Some(run) = Run::of(event) else {
        return Vec::new();
    };
    let (start, end) = match &usage.timeline {
        Some(timeline) => (nanos(timeline.dispatched), nanos(timeline.completed)),
        None => (nanos(usage.event_at), nanos(usage.event_at)),
    };
    let base = attributes(&usage, &run);
    let point = |name, unit, value, extra: Option<&str>| Point {
        name,
        unit,
        start_unix_nano: start,
        end_unix_nano: end.max(start),
        value,
        attributes: base
            .iter()
            .cloned()
            .chain(extra.map(|kind| (TOKEN_TYPE.to_owned(), AttrValue::Str(kind.to_owned()))))
            .collect(),
    };
    let mut points = vec![point(CALLS, "{call}", PointValue::Int(1), None)];
    for (kind, count) in [
        ("input", run.prompt_tokens),
        ("output", run.completion_tokens),
    ] {
        if count > 0 {
            points.push(point(
                TOKENS,
                "{token}",
                PointValue::Int(i64::try_from(count).unwrap_or(i64::MAX)),
                Some(kind),
            ));
        }
    }
    if let Some(cost) = usage.cost.amount().to_f64().filter(|cost| cost.is_finite()) {
        points.push(point(COST, "", PointValue::Double(cost), None));
    }
    points
}

fn sum(left: PointValue, right: PointValue) -> PointValue {
    match (left, right) {
        (PointValue::Int(a), PointValue::Int(b)) => PointValue::Int(a.saturating_add(b)),
        (PointValue::Double(a), PointValue::Double(b)) => PointValue::Double(a + b),
        (kept, _) => kept,
    }
}

/// Points of one series (same name and attributes) added into one delta over the span of
/// their intervals, so a batch never sends overlapping points for a series.
pub fn aggregate(points: Vec<Point>) -> Vec<Point> {
    let mut merged: Vec<Point> = Vec::new();
    for point in points {
        match merged
            .iter_mut()
            .find(|own| own.name == point.name && own.attributes == point.attributes)
        {
            Some(own) => {
                own.start_unix_nano = own.start_unix_nano.min(point.start_unix_nano);
                own.end_unix_nano = own.end_unix_nano.max(point.end_unix_nano);
                own.value = sum(own.value, point.value);
            }
            None => merged.push(point),
        }
    }
    merged
}
