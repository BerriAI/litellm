//! Streaming latency probe (adr_007 §5, G2; plan ruling E-T31-1). k6 cannot timestamp an SSE
//! event, so this sends open-loop streaming requests through the gateway and directly to the
//! benchmark upstream during the same window. Per request it records the time to the first
//! content event and to the end of the stream, both measured from the scheduled tick, over a
//! keep-alive connection pool. Failed or timed-out requests are infinite latency. Quantiles come
//! from HdrHistogram (3 significant digits, nearest rank) and the raw samples are saved next to
//! the report.

use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use hdrhistogram::Histogram;
use http_body_util::{BodyExt, Full};
use hyper::header::{AUTHORIZATION, CONTENT_TYPE};
use hyper::{Request, Uri};
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::TokioExecutor;
use serde_json::{Value, json};
use tokio::task::JoinSet;
use tokio::time::{Instant, MissedTickBehavior, interval_at, timeout_at};
use url::Url;

use crate::XtaskError;

/// Usage line of `xtask ttfb-probe`.
pub const USAGE: &str = "usage: xtask ttfb-probe --gateway URL --direct URL --rate N --duration DUR --out FILE [--model NAME] [--api-key-env VAR]";

/// Highest accepted `--rate` (requests per second per target).
pub const MAX_RATE: u32 = 10_000;

const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const INFINITE_US: u64 = 3_600_000_000;
const SIGNIFICANT_DIGITS: u8 = 3;
const DEFAULT_MODEL: &str = "bench";
const PROMPT_FILLER_BYTES: usize = 1000;
const INFINITE_TEXT: &str = "inf";

type HttpClient = Client<HttpConnector, Full<Bytes>>;

fn bench_error(message: impl std::fmt::Display) -> XtaskError {
    XtaskError::Bench(message.to_string())
}

/// Command-line input of `xtask ttfb-probe`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeArgs {
    /// Probe settings; `api_key` stays empty until resolved from `api_key_env`.
    pub config: ProbeConfig,
    /// Report file. The raw samples go to [`samples_path`] of it.
    pub out: PathBuf,
    /// Environment variable holding the bearer token sent to both targets.
    pub api_key_env: Option<String>,
}

impl ProbeArgs {
    /// Parses the flags after the subcommand name.
    pub fn parse(flags: &[String]) -> Result<Self, XtaskError> {
        let mut gateway = None;
        let mut direct = None;
        let mut rate = None;
        let mut duration = None;
        let mut out = None;
        let mut model = None;
        let mut api_key_env = None;
        let mut iter = flags.iter();
        while let Some(flag) = iter.next() {
            let value = iter
                .next()
                .ok_or_else(|| bench_error(format!("`{flag}` needs a value")))?;
            let taken = match flag.as_str() {
                "--gateway" => gateway.replace(parse_url(value)?).is_some(),
                "--direct" => direct.replace(parse_url(value)?).is_some(),
                "--rate" => rate.replace(parse_rate(value)?).is_some(),
                "--duration" => duration.replace(parse_duration(value)?).is_some(),
                "--out" => out.replace(PathBuf::from(value)).is_some(),
                "--model" => model.replace(value.clone()).is_some(),
                "--api-key-env" => api_key_env.replace(value.clone()).is_some(),
                other => return Err(bench_error(format!("unknown flag `{other}`"))),
            };
            if taken {
                return Err(bench_error(format!("`{flag}` given twice")));
            }
        }
        let missing = |name: &str| bench_error(format!("missing `{name}`"));
        Ok(Self {
            config: ProbeConfig {
                gateway: gateway.ok_or_else(|| missing("--gateway"))?,
                direct: direct.ok_or_else(|| missing("--direct"))?,
                rate: rate.ok_or_else(|| missing("--rate"))?,
                duration: duration.ok_or_else(|| missing("--duration"))?,
                model: model.unwrap_or_else(|| DEFAULT_MODEL.to_owned()),
                api_key: None,
            },
            out: out.ok_or_else(|| missing("--out"))?,
            api_key_env,
        })
    }
}

fn parse_url(value: &str) -> Result<Url, XtaskError> {
    let url = Url::parse(value)?;
    if url.scheme() != "http" || url.host_str().is_none() {
        return Err(bench_error(format!(
            "`{value}` is not a plain http URL (TLS terminates in front of the gateway, adr_007 §2)"
        )));
    }
    Ok(url)
}

fn parse_rate(value: &str) -> Result<u32, XtaskError> {
    value
        .parse::<u32>()
        .map_err(|_| bench_error(format!("`{value}` is not a positive rate")))
        .and_then(validate_rate)
}

fn validate_rate(rate: u32) -> Result<u32, XtaskError> {
    if (1..=MAX_RATE).contains(&rate) {
        return Ok(rate);
    }
    Err(bench_error(format!(
        "rate {rate} is outside 1..={MAX_RATE} requests/s"
    )))
}

fn parse_duration(value: &str) -> Result<Duration, XtaskError> {
    match humantime::parse_duration(value) {
        Ok(duration) if !duration.is_zero() => Ok(duration),
        Ok(_) => Err(bench_error("duration must be positive")),
        Err(err) => Err(bench_error(format!("invalid duration `{value}`: {err}"))),
    }
}

/// Resolved probe settings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeConfig {
    /// Chat completions URL through the gateway.
    pub gateway: Url,
    /// Chat completions URL of the benchmark upstream.
    pub direct: Url,
    /// Streaming requests per second sent to each target.
    pub rate: u32,
    /// Length of the sampling window.
    pub duration: Duration,
    /// Model name placed in the request body.
    pub model: String,
    /// Bearer token sent to both targets.
    pub api_key: Option<String>,
}

/// Latency of one request, measured from its scheduled tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Timings {
    /// To the first content event.
    pub ttfb_us: u64,
    /// To the end of the stream.
    pub e2e_us: u64,
}

/// What one scheduled request produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// A 2xx stream with at least one content event, read to its end.
    Completed(Timings),
    /// Anything else; it counts as infinite latency (adr_007 §5).
    Failed(String),
}

/// One raw sample.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sample {
    /// Scheduled send time relative to the start of the window.
    pub scheduled_offset_us: u64,
    /// Result of the request.
    pub outcome: Outcome,
}

/// A quantile value; failures make it infinite.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Latency {
    /// Finite, in microseconds.
    Micros(u64),
    /// Reached a failed or timed-out request.
    Infinite,
}

impl Latency {
    fn to_json(self) -> Value {
        match self {
            Self::Micros(us) => Value::from(us),
            Self::Infinite => Value::from(INFINITE_TEXT),
        }
    }
}

/// Quantiles of one measured quantity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Quantiles {
    /// Median.
    pub p50: Latency,
    /// 99th percentile.
    pub p99: Latency,
    /// Largest sample.
    pub max: Latency,
}

impl Quantiles {
    fn to_json(self) -> Value {
        json!({
            "p50_us": self.p50.to_json(),
            "p99_us": self.p99.to_json(),
            "max_us": self.max.to_json(),
        })
    }
}

/// Everything measured for one target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetReport {
    /// Requests scheduled in the window.
    pub count: u64,
    /// Failed or timed-out requests.
    pub errors: u64,
    /// Time to the first content event.
    pub ttfb: Quantiles,
    /// Time to the end of the stream.
    pub e2e: Quantiles,
    /// Message of the first failure.
    pub first_error: Option<String>,
    /// Raw samples in completion order.
    pub samples: Vec<Sample>,
}

impl TargetReport {
    fn from_samples(samples: Vec<Sample>) -> Result<Self, XtaskError> {
        let completed = || {
            samples.iter().filter_map(|sample| match &sample.outcome {
                Outcome::Completed(timings) => Some(*timings),
                Outcome::Failed(_) => None,
            })
        };
        let first_error = samples.iter().find_map(|sample| match &sample.outcome {
            Outcome::Failed(message) => Some(message.clone()),
            Outcome::Completed(_) => None,
        });
        let count = u64::try_from(samples.len()).map_err(bench_error)?;
        let errors = count - u64::try_from(completed().count()).map_err(bench_error)?;
        Ok(Self {
            count,
            errors,
            ttfb: quantiles(completed().map(|t| t.ttfb_us), errors)?,
            e2e: quantiles(completed().map(|t| t.e2e_us), errors)?,
            first_error,
            samples,
        })
    }

    fn to_json(&self) -> Value {
        json!({
            "count": self.count,
            "errors": self.errors,
            "ttfb": self.ttfb.to_json(),
            "e2e": self.e2e.to_json(),
            "first_error": self.first_error,
        })
    }
}

fn quantiles(finite_us: impl Iterator<Item = u64>, failures: u64) -> Result<Quantiles, XtaskError> {
    let mut histogram = Histogram::<u64>::new_with_bounds(1, INFINITE_US, SIGNIFICANT_DIGITS)
        .map_err(bench_error)?;
    for value in finite_us {
        histogram
            .record(value.clamp(1, INFINITE_US - 1))
            .map_err(bench_error)?;
    }
    histogram
        .record_n(INFINITE_US, failures)
        .map_err(bench_error)?;
    if histogram.is_empty() {
        return Err(bench_error("no request was scheduled in the window"));
    }
    let latency = |value: u64| {
        if histogram.equivalent(value, INFINITE_US) {
            Latency::Infinite
        } else {
            Latency::Micros(value)
        }
    };
    Ok(Quantiles {
        p50: latency(histogram.value_at_quantile(0.50)),
        p99: latency(histogram.value_at_quantile(0.99)),
        max: latency(histogram.max()),
    })
}

/// Both targets measured in the same window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeReport {
    /// Wall-clock start of the window.
    pub started_at_unix_ms: u64,
    /// Through the gateway.
    pub gateway: TargetReport,
    /// Directly to the benchmark upstream.
    pub direct: TargetReport,
}

/// Runs both targets concurrently for `config.duration` on one shared keep-alive pool.
pub async fn run(config: &ProbeConfig) -> Result<ProbeReport, XtaskError> {
    let period = Duration::from_secs(1) / validate_rate(config.rate)?;
    let mut connector = HttpConnector::new();
    connector.set_nodelay(true);
    let client: HttpClient = Client::builder(TokioExecutor::new()).build(connector);
    let gateway = Target::new(&config.gateway, config)?;
    let direct = Target::new(&config.direct, config)?;
    let started_at_unix_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(bench_error)?
        .as_millis();
    let started_at_unix_ms = u64::try_from(started_at_unix_ms).map_err(bench_error)?;
    let start = Instant::now();
    let end = start + config.duration;
    let (gateway, direct) = tokio::join!(
        probe_target(client.clone(), gateway, period, start, end),
        probe_target(client, direct, period, start, end),
    );
    Ok(ProbeReport {
        started_at_unix_ms,
        gateway: TargetReport::from_samples(gateway?)?,
        direct: TargetReport::from_samples(direct?)?,
    })
}

/// Where [`write_report`] puts the raw samples for a report written to `out`.
pub fn samples_path(out: &Path) -> PathBuf {
    out.with_extension("samples.tsv")
}

/// Writes the JSON report, including the gateway-minus-direct differences (adr_007 G2), and the
/// raw samples as TSV next to it (failures as `inf`).
pub fn write_report(
    out: &Path,
    config: &ProbeConfig,
    report: &ProbeReport,
) -> Result<(), XtaskError> {
    let samples = samples_path(out);
    let document = json!({
        "started_at_unix_ms": report.started_at_unix_ms,
        "gateway_url": config.gateway.as_str(),
        "direct_url": config.direct.as_str(),
        "rate_per_second": config.rate,
        "duration_s": config.duration.as_secs_f64(),
        "samples_file": samples.display().to_string(),
        "gateway": report.gateway.to_json(),
        "direct": report.direct.to_json(),
        "added_ttfb_p50_us": added(report.gateway.ttfb.p50, report.direct.ttfb.p50),
        "added_ttfb_p99_us": added(report.gateway.ttfb.p99, report.direct.ttfb.p99),
        "added_e2e_p50_us": added(report.gateway.e2e.p50, report.direct.e2e.p50),
        "added_e2e_p99_us": added(report.gateway.e2e.p99, report.direct.e2e.p99),
    });
    std::fs::write(out, format!("{document:#}\n"))?;
    std::fs::write(&samples, samples_tsv(report))?;
    Ok(())
}

fn added(gateway: Latency, direct: Latency) -> Value {
    match (gateway, direct) {
        (Latency::Micros(g), Latency::Micros(d)) => {
            i64::try_from(i128::from(g) - i128::from(d)).map_or(Value::Null, Value::from)
        }
        (Latency::Infinite, Latency::Micros(_)) => Value::from(INFINITE_TEXT),
        (_, Latency::Infinite) => Value::Null,
    }
}

fn samples_tsv(report: &ProbeReport) -> String {
    let rows = [("gateway", &report.gateway), ("direct", &report.direct)]
        .into_iter()
        .flat_map(|(name, target)| target.samples.iter().map(move |sample| (name, sample)))
        .map(|(name, sample)| {
            let (ttfb, e2e, error) = match &sample.outcome {
                Outcome::Completed(t) => {
                    (t.ttfb_us.to_string(), t.e2e_us.to_string(), String::new())
                }
                Outcome::Failed(message) => (
                    INFINITE_TEXT.to_owned(),
                    INFINITE_TEXT.to_owned(),
                    message.replace(['\t', '\n', '\r'], " "),
                ),
            };
            format!(
                "{name}\t{}\t{ttfb}\t{e2e}\t{error}\n",
                sample.scheduled_offset_us
            )
        });
    std::iter::once("target\tscheduled_offset_us\tttfb_us\te2e_us\terror\n".to_owned())
        .chain(rows)
        .collect()
}

#[derive(Debug, Clone)]
struct Target {
    uri: Uri,
    authorization: Option<String>,
    body: Bytes,
}

impl Target {
    fn new(url: &Url, config: &ProbeConfig) -> Result<Self, XtaskError> {
        let body = json!({
            "model": config.model,
            "stream": true,
            "stream_options": {"include_usage": true},
            "max_tokens": 256,
            "messages": [
                {"role": "system", "content": "You are a benchmark target."},
                {"role": "user", "content": "x".repeat(PROMPT_FILLER_BYTES)},
            ],
        });
        Ok(Self {
            uri: url.as_str().parse::<Uri>().map_err(bench_error)?,
            authorization: config.api_key.as_ref().map(|key| format!("Bearer {key}")),
            body: Bytes::from(body.to_string()),
        })
    }
}

async fn probe_target(
    client: HttpClient,
    target: Target,
    period: Duration,
    start: Instant,
    end: Instant,
) -> Result<Vec<Sample>, XtaskError> {
    let mut ticker = interval_at(start, period);
    ticker.set_missed_tick_behavior(MissedTickBehavior::Burst);
    let mut tasks = JoinSet::new();
    let mut samples = Vec::new();
    loop {
        tokio::select! {
            scheduled = ticker.tick() => {
                if scheduled >= end {
                    break;
                }
                let (client, target) = (client.clone(), target.clone());
                tasks.spawn(async move {
                    Sample {
                        scheduled_offset_us: micros(scheduled - start),
                        outcome: measure(&client, &target, scheduled).await,
                    }
                });
            }
            Some(joined) = tasks.join_next() => samples.push(joined.map_err(bench_error)?),
        }
    }
    while let Some(joined) = tasks.join_next().await {
        samples.push(joined.map_err(bench_error)?);
    }
    Ok(samples)
}

fn micros(duration: Duration) -> u64 {
    u64::try_from(duration.as_micros()).unwrap_or(u64::MAX)
}

async fn measure(client: &HttpClient, target: &Target, scheduled: Instant) -> Outcome {
    match timeout_at(
        scheduled + REQUEST_TIMEOUT,
        timings(client, target, scheduled),
    )
    .await
    {
        Ok(Ok(timings)) => Outcome::Completed(timings),
        Ok(Err(err)) => Outcome::Failed(err.to_string()),
        Err(_) => Outcome::Failed(format!(
            "no complete response from {} within {REQUEST_TIMEOUT:?}",
            target.uri
        )),
    }
}

async fn timings(
    client: &HttpClient,
    target: &Target,
    scheduled: Instant,
) -> Result<Timings, XtaskError> {
    let mut builder = Request::post(target.uri.clone()).header(CONTENT_TYPE, "application/json");
    if let Some(authorization) = &target.authorization {
        builder = builder.header(AUTHORIZATION, authorization);
    }
    let request = builder
        .body(Full::new(target.body.clone()))
        .map_err(bench_error)?;
    let response = client.request(request).await.map_err(bench_error)?;
    if !response.status().is_success() {
        return Err(bench_error(format!(
            "{} answered {}",
            target.uri,
            response.status()
        )));
    }
    let mut body = response.into_body();
    let mut scan = ContentEventScan::default();
    let mut ttfb = None;
    while let Some(frame) = body.frame().await {
        let frame = frame.map_err(bench_error)?;
        if let (None, Some(data)) = (ttfb, frame.data_ref())
            && scan.feed(data)
        {
            ttfb = Some(micros(scheduled.elapsed()));
        }
    }
    let e2e_us = micros(scheduled.elapsed());
    ttfb.map(|ttfb_us| Timings { ttfb_us, e2e_us })
        .ok_or_else(|| bench_error("stream ended without a content event"))
}

#[derive(Default)]
struct ContentEventScan {
    pending: Vec<u8>,
}

impl ContentEventScan {
    fn feed(&mut self, chunk: &[u8]) -> bool {
        self.pending.extend_from_slice(chunk);
        while let Some(end) = self.pending.iter().position(|byte| *byte == b'\n') {
            let line: Vec<u8> = self.pending.drain(..=end).collect();
            if is_content_line(&line) {
                return true;
            }
        }
        false
    }
}

fn is_content_line(line: &[u8]) -> bool {
    let Ok(text) = std::str::from_utf8(line) else {
        return false;
    };
    let Some(payload) = text.trim().strip_prefix("data:") else {
        return false;
    };
    serde_json::from_str::<Value>(payload.trim())
        .ok()
        .and_then(|event| {
            event
                .pointer("/choices/0/delta/content")
                .and_then(Value::as_str)
                .map(|content| !content.is_empty())
        })
        .unwrap_or(false)
}
