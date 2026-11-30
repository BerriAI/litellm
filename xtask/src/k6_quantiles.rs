//! Nearest-rank quantiles of a G3 k6 run from its raw `--out json` samples (adr_007 §5, plan
//! ruling E-T31-2 ①). Hot-organization series only take `scenario=sample` points and the
//! stream baseline only `scenario=direct_stream`, so warm-up and background samples are
//! discarded. A value at or above the failure sentinel of `xtask/bench/g3_hot_account.js` is an
//! infinite latency.

use std::io::BufRead;

use serde_json::{Value, json};

use crate::XtaskError;

/// Value the k6 script writes for a failed request, in milliseconds.
pub const FAILURE_MS: f64 = 3_600_000.0;

const SAMPLE_SCENARIO: &str = "sample";
const DIRECT_SCENARIO: &str = "direct_stream";
const NON_STREAM_OVERHEAD: &str = "overhead_nonstream_ms";
const STREAM_GATEWAY: &str = "e2e_stream_ms";
const STREAM_DIRECT: &str = "e2e_stream_direct_ms";

fn bench_error(message: impl std::fmt::Display) -> XtaskError {
    XtaskError::Bench(message.to_string())
}

/// A quantile in milliseconds, infinite when it lands on a failure.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Quantile {
    /// Finite value.
    Millis(f64),
    /// A failed request.
    Infinite,
}

impl Quantile {
    fn to_json(self) -> Value {
        match self {
            Self::Millis(ms) => Value::from(ms),
            Self::Infinite => Value::from("inf"),
        }
    }

    fn minus(self, baseline: Self) -> Value {
        match (self, baseline) {
            (Self::Millis(a), Self::Millis(b)) => Value::from(a - b),
            (Self::Infinite, Self::Millis(_)) => Value::from("inf"),
            (_, Self::Infinite) => Value::Null,
        }
    }
}

/// Quantiles of one metric in one scenario.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeriesQuantiles {
    /// Samples kept.
    pub count: usize,
    /// Samples at the failure sentinel.
    pub failures: usize,
    /// Median.
    pub p50: Quantile,
    /// 99th percentile.
    pub p99: Quantile,
}

impl SeriesQuantiles {
    fn from_values(mut values: Vec<f64>, label: &str) -> Result<Self, XtaskError> {
        if values.is_empty() {
            return Err(bench_error(format!("no samples for {label}")));
        }
        values.sort_by(f64::total_cmp);
        let at = |permille: usize| {
            let rank = (permille * values.len()).div_ceil(1000).max(1);
            values
                .get(rank - 1)
                .map_or(Quantile::Infinite, |&value| quantile(value))
        };
        Ok(Self {
            count: values.len(),
            failures: values.iter().filter(|v| **v >= FAILURE_MS).count(),
            p50: at(500),
            p99: at(990),
        })
    }

    fn to_json(self) -> Value {
        json!({
            "count": self.count,
            "failures": self.failures,
            "p50_ms": self.p50.to_json(),
            "p99_ms": self.p99.to_json(),
        })
    }
}

fn quantile(value: f64) -> Quantile {
    if value >= FAILURE_MS {
        Quantile::Infinite
    } else {
        Quantile::Millis(value)
    }
}

/// The G3 series of one run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct G3Quantiles {
    /// `E2E_i - U_i` of hot non-stream requests in the sampling window.
    pub non_stream_overhead: SeriesQuantiles,
    /// Hot stream E2E through the gateway in the sampling window.
    pub stream_gateway: SeriesQuantiles,
    /// Stream E2E straight to the mock in the same window.
    pub stream_direct: SeriesQuantiles,
}

impl G3Quantiles {
    /// JSON summary, including the stream overhead `Q(gateway) - Q(direct)`.
    pub fn to_json(&self) -> Value {
        json!({
            "non_stream_overhead": self.non_stream_overhead.to_json(),
            "stream_gateway_e2e": self.stream_gateway.to_json(),
            "stream_direct_e2e": self.stream_direct.to_json(),
            "stream_overhead_p50_ms": self.stream_gateway.p50.minus(self.stream_direct.p50),
            "stream_overhead_p99_ms": self.stream_gateway.p99.minus(self.stream_direct.p99),
        })
    }
}

/// Reads k6 JSON lines and computes the G3 series.
pub fn compute(raw: impl BufRead) -> Result<G3Quantiles, XtaskError> {
    let mut non_stream = Vec::new();
    let mut gateway = Vec::new();
    let mut direct = Vec::new();
    for (index, line) in raw.lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let point: Value = serde_json::from_str(&line)
            .map_err(|err| bench_error(format!("raw line {}: {err}", index + 1)))?;
        if point.get("type").and_then(Value::as_str) != Some("Point") {
            continue;
        }
        let metric = point.get("metric").and_then(Value::as_str);
        let scenario = point.pointer("/data/tags/scenario").and_then(Value::as_str);
        let series = match (metric, scenario) {
            (Some(NON_STREAM_OVERHEAD), Some(SAMPLE_SCENARIO)) => &mut non_stream,
            (Some(STREAM_GATEWAY), Some(SAMPLE_SCENARIO)) => &mut gateway,
            (Some(STREAM_DIRECT), Some(DIRECT_SCENARIO)) => &mut direct,
            _ => continue,
        };
        let value = point
            .pointer("/data/value")
            .and_then(Value::as_f64)
            .ok_or_else(|| bench_error(format!("raw line {} has no numeric value", index + 1)))?;
        series.push(value);
    }
    Ok(G3Quantiles {
        non_stream_overhead: SeriesQuantiles::from_values(
            non_stream,
            "overhead_nonstream_ms{scenario=sample}",
        )?,
        stream_gateway: SeriesQuantiles::from_values(gateway, "e2e_stream_ms{scenario=sample}")?,
        stream_direct: SeriesQuantiles::from_values(
            direct,
            "e2e_stream_direct_ms{scenario=direct_stream}",
        )?,
    })
}

/// The shapes of the adr_007 §4 mixed scenario, in report order.
pub const SHAPES: [&str; 7] = [
    "call_nonstream",
    "call_stream",
    "bg_create",
    "bg_poll",
    "resource_get",
    "resource_create",
    "asyncjob_create",
];

/// Per-shape quantiles of the G1 mixed run.
#[derive(Debug, Clone, PartialEq)]
pub struct ShapeQuantiles {
    /// Quantiles of each shape in the sampling window, keyed by shape name.
    pub per_shape: std::collections::BTreeMap<String, SeriesQuantiles>,
}

impl ShapeQuantiles {
    /// JSON summary keyed by shape.
    pub fn to_json(&self) -> Value {
        Value::Object(
            self.per_shape
                .iter()
                .map(|(shape, series)| (shape.clone(), series.to_json()))
                .collect(),
        )
    }
}

fn shape_metric(shape: &str) -> String {
    format!("shape_{shape}_ms")
}

/// Reads k6 JSON lines and computes the per-shape series of the mixed scenario. Only
/// `scenario=sample` points count, and every shape needs sampling-window points.
pub fn compute_shapes(raw: impl BufRead) -> Result<ShapeQuantiles, XtaskError> {
    let metrics: Vec<(String, &str)> = SHAPES
        .iter()
        .map(|shape| (shape_metric(shape), *shape))
        .collect();
    let mut series: std::collections::BTreeMap<&str, Vec<f64>> = std::collections::BTreeMap::new();
    for (index, line) in raw.lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let point: Value = serde_json::from_str(&line)
            .map_err(|err| bench_error(format!("raw line {}: {err}", index + 1)))?;
        if point.get("type").and_then(Value::as_str) != Some("Point") {
            continue;
        }
        let scenario = point.pointer("/data/tags/scenario").and_then(Value::as_str);
        let metric = point.get("metric").and_then(Value::as_str);
        let shape = metrics
            .iter()
            .find(|(name, _)| Some(name.as_str()) == metric)
            .map(|(_, shape)| *shape);
        let (Some(shape), Some(SAMPLE_SCENARIO)) = (shape, scenario) else {
            continue;
        };
        let value = point
            .pointer("/data/value")
            .and_then(Value::as_f64)
            .ok_or_else(|| bench_error(format!("raw line {} has no numeric value", index + 1)))?;
        series.entry(shape).or_default().push(value);
    }
    let per_shape = SHAPES
        .iter()
        .map(|shape| {
            let values = series.remove(shape).unwrap_or_default();
            SeriesQuantiles::from_values(
                values,
                &format!("{}{{scenario=sample}}", shape_metric(shape)),
            )
            .map(|quantiles| ((*shape).to_owned(), quantiles))
        })
        .collect::<Result<_, _>>()?;
    Ok(ShapeQuantiles { per_shape })
}
