//! Nearest-rank quantiles of the raw durations of one span name, read from the JSON Lines the
//! OpenTelemetry Collector file exporter writes (adr_007 §5, never a Prometheus histogram).

use std::io::BufRead;

use serde_json::Value;

use crate::XtaskError;

const NANOS_PER_MILLI: f64 = 1_000_000.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpanQuantiles {
    pub count: u64,
    pub p50_ms: f64,
    pub p99_ms: f64,
}

fn span_error(message: impl std::fmt::Display) -> XtaskError {
    XtaskError::Bench(format!("span quantiles: {message}"))
}

fn nanos(span: &Value, key: &str, line: usize) -> Result<u64, XtaskError> {
    let value = span
        .get(key)
        .ok_or_else(|| span_error(format!("line {line}: span has no `{key}`")))?;
    value
        .as_u64()
        .or_else(|| value.as_str().and_then(|text| text.parse().ok()))
        .ok_or_else(|| span_error(format!("line {line}: `{key}` is not an unsigned integer")))
}

fn spans_of(document: &Value) -> impl Iterator<Item = &Value> {
    ["resourceSpans", "scopeSpans", "spans"]
        .iter()
        .fold(vec![document], |layer, key| {
            layer
                .into_iter()
                .filter_map(|value| value.get(*key).and_then(Value::as_array))
                .flatten()
                .collect()
        })
        .into_iter()
}

fn nearest_rank(sorted: &[f64], permille: usize) -> f64 {
    let rank = (permille * sorted.len()).div_ceil(1000).max(1);
    sorted.get(rank - 1).copied().unwrap_or(f64::INFINITY)
}

pub fn compute(spans: impl BufRead, span_name: &str) -> Result<SpanQuantiles, XtaskError> {
    let mut durations = Vec::new();
    for (index, line) in spans.lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let document: Value = serde_json::from_str(&line)
            .map_err(|err| span_error(format!("line {}: {err}", index + 1)))?;
        for span in spans_of(&document) {
            if span.get("name").and_then(Value::as_str) != Some(span_name) {
                continue;
            }
            let start = nanos(span, "startTimeUnixNano", index + 1)?;
            let end = nanos(span, "endTimeUnixNano", index + 1)?;
            let elapsed = end.checked_sub(start).ok_or_else(|| {
                span_error(format!("line {}: span ends before it starts", index + 1))
            })?;
            durations.push(elapsed as f64 / NANOS_PER_MILLI);
        }
    }
    if durations.is_empty() {
        return Err(span_error(format!(
            "no span named `{span_name}` in the input"
        )));
    }
    durations.sort_by(f64::total_cmp);
    Ok(SpanQuantiles {
        count: durations.len() as u64,
        p50_ms: nearest_rank(&durations, 500),
        p99_ms: nearest_rank(&durations, 990),
    })
}
