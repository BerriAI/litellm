//! Streaming time-to-first-content-event probe (adr_007 §5, G2). k6 cannot timestamp an SSE
//! event, so this sends open-loop streaming requests through the gateway and directly to the
//! benchmark upstream during the same window and records both in HdrHistogram (3 significant
//! digits).

use std::path::{Path, PathBuf};
use std::time::Duration;

use bytes::Bytes;
use hdrhistogram::Histogram;
use http_body_util::{BodyExt, Full};
use hyper::Request;
use hyper::header::{AUTHORIZATION, CONTENT_TYPE, HOST};
use hyper_util::rt::TokioIo;
use serde_json::{Value, json};
use tokio::net::TcpStream;
use tokio::task::JoinSet;
use tokio::time::{Instant, MissedTickBehavior, interval, timeout};
use url::Url;

use crate::XtaskError;

/// Usage line of `xtask ttfb-probe`.
pub const USAGE: &str = "usage: xtask ttfb-probe --gateway URL --direct URL --rate N --duration DUR --out FILE [--model NAME] [--api-key-env VAR]";

const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_TRACKABLE_US: u64 = 3_600_000_000;
const SIGNIFICANT_DIGITS: u8 = 3;
const DEFAULT_MODEL: &str = "bench";
const PROMPT_FILLER_BYTES: usize = 1000;

fn bench_error(message: impl std::fmt::Display) -> XtaskError {
    XtaskError::Bench(message.to_string())
}

/// Command-line input of `xtask ttfb-probe`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeArgs {
    /// Chat completions URL through the gateway.
    pub gateway: Url,
    /// Chat completions URL of the benchmark upstream.
    pub direct: Url,
    /// Streaming requests per second sent to each target.
    pub rate: u32,
    /// Length of the sampling window.
    pub duration: Duration,
    /// Report file.
    pub out: PathBuf,
    /// Model name placed in the request body.
    pub model: String,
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
            gateway: gateway.ok_or_else(|| missing("--gateway"))?,
            direct: direct.ok_or_else(|| missing("--direct"))?,
            rate: rate.ok_or_else(|| missing("--rate"))?,
            duration: duration.ok_or_else(|| missing("--duration"))?,
            out: out.ok_or_else(|| missing("--out"))?,
            model: model.unwrap_or_else(|| DEFAULT_MODEL.to_owned()),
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
    match value.parse::<u32>() {
        Ok(rate) if rate > 0 => Ok(rate),
        _ => Err(bench_error(format!("`{value}` is not a positive rate"))),
    }
}

fn parse_duration(value: &str) -> Result<Duration, XtaskError> {
    match humantime::parse_duration(value) {
        Ok(duration) if !duration.is_zero() => Ok(duration),
        Ok(_) => Err(bench_error("duration must be positive")),
        Err(err) => Err(bench_error(format!("invalid duration `{value}`: {err}"))),
    }
}

/// Resolved probe settings.
#[derive(Debug, Clone)]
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

/// Time-to-first-content-event statistics of one target, in microseconds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetStats {
    /// Requests that produced a first content event.
    pub count: u64,
    /// Failed or timed-out requests (an infinite latency in adr_007 §5).
    pub errors: u64,
    /// Median.
    pub p50_us: u64,
    /// 99th percentile.
    pub p99_us: u64,
    /// Largest sample.
    pub max_us: u64,
    /// Message of the first failure.
    pub first_error: Option<String>,
}

/// Both targets measured in the same window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeReport {
    /// Through the gateway.
    pub gateway: TargetStats,
    /// Directly to the benchmark upstream.
    pub direct: TargetStats,
}

impl TargetStats {
    fn to_json(&self) -> Value {
        json!({
            "count": self.count,
            "errors": self.errors,
            "p50_us": self.p50_us,
            "p99_us": self.p99_us,
            "max_us": self.max_us,
            "first_error": self.first_error,
        })
    }
}

/// Runs both targets concurrently for `config.duration`.
pub async fn run(config: &ProbeConfig) -> Result<ProbeReport, XtaskError> {
    let gateway = Target::new(&config.gateway, config)?;
    let direct = Target::new(&config.direct, config)?;
    let (gateway, direct) = tokio::join!(
        probe_target(gateway, config.rate, config.duration),
        probe_target(direct, config.rate, config.duration),
    );
    Ok(ProbeReport {
        gateway: gateway?,
        direct: direct?,
    })
}

/// Writes the report as JSON, including `added_*_us` (gateway minus direct, adr_007 G2).
pub fn write_report(
    path: &Path,
    config: &ProbeConfig,
    report: &ProbeReport,
) -> Result<(), XtaskError> {
    let added = |gateway: u64, direct: u64| i128::from(gateway) - i128::from(direct);
    let document = json!({
        "rate_per_second": config.rate,
        "duration_s": config.duration.as_secs_f64(),
        "gateway": report.gateway.to_json(),
        "direct": report.direct.to_json(),
        "added_p50_us": i64::try_from(added(report.gateway.p50_us, report.direct.p50_us)).ok(),
        "added_p99_us": i64::try_from(added(report.gateway.p99_us, report.direct.p99_us)).ok(),
    });
    std::fs::write(path, format!("{document:#}\n"))?;
    Ok(())
}

#[derive(Debug, Clone)]
struct Target {
    address: String,
    authority: String,
    path_and_query: String,
    authorization: Option<String>,
    body: Bytes,
}

impl Target {
    fn new(url: &Url, config: &ProbeConfig) -> Result<Self, XtaskError> {
        let host = url
            .host_str()
            .ok_or_else(|| bench_error(format!("`{url}` has no host")))?;
        let port = url.port_or_known_default().unwrap_or(80);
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
        let query = url.query().map(|q| format!("?{q}")).unwrap_or_default();
        Ok(Self {
            address: format!("{host}:{port}"),
            authority: url.authority().to_owned(),
            path_and_query: format!("{}{query}", url.path()),
            authorization: config.api_key.as_ref().map(|key| format!("Bearer {key}")),
            body: Bytes::from(body.to_string()),
        })
    }
}

async fn probe_target(
    target: Target,
    rate: u32,
    window: Duration,
) -> Result<TargetStats, XtaskError> {
    let mut histogram = Histogram::<u64>::new_with_bounds(1, MAX_TRACKABLE_US, SIGNIFICANT_DIGITS)
        .map_err(bench_error)?;
    let mut errors = 0u64;
    let mut first_error = None;
    let mut tasks: JoinSet<Result<Duration, XtaskError>> = JoinSet::new();
    let mut ticker = interval(Duration::from_secs(1) / rate);
    ticker.set_missed_tick_behavior(MissedTickBehavior::Burst);
    let end = Instant::now() + window;
    let mut record =
        |outcome: Result<Result<Duration, XtaskError>, tokio::task::JoinError>| match outcome {
            Ok(Ok(ttfb)) => histogram
                .saturating_record(u64::try_from(ttfb.as_micros()).unwrap_or(u64::MAX).max(1)),
            Ok(Err(err)) => {
                errors += 1;
                first_error.get_or_insert_with(|| err.to_string());
            }
            Err(err) => {
                errors += 1;
                first_error.get_or_insert_with(|| err.to_string());
            }
        };
    loop {
        tokio::select! {
            _ = ticker.tick() => {
                if Instant::now() >= end {
                    break;
                }
                tasks.spawn(timed_request(target.clone()));
            }
            Some(outcome) = tasks.join_next() => record(outcome),
        }
    }
    while let Some(outcome) = tasks.join_next().await {
        record(outcome);
    }
    Ok(TargetStats {
        count: histogram.len(),
        errors,
        p50_us: histogram.value_at_quantile(0.50),
        p99_us: histogram.value_at_quantile(0.99),
        max_us: histogram.max(),
        first_error,
    })
}

async fn timed_request(target: Target) -> Result<Duration, XtaskError> {
    match timeout(REQUEST_TIMEOUT, first_content_latency(&target)).await {
        Ok(result) => result,
        Err(_) => Err(bench_error(format!(
            "no complete response from {} within {REQUEST_TIMEOUT:?}",
            target.authority
        ))),
    }
}

/// Connects first, then times from sending the request to the first content event, and drains
/// the rest of the stream so the server settles a completed request.
async fn first_content_latency(target: &Target) -> Result<Duration, XtaskError> {
    let stream = TcpStream::connect(&target.address).await?;
    stream.set_nodelay(true)?;
    let (mut sender, connection) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
        .await
        .map_err(bench_error)?;
    tokio::spawn(connection);
    let mut builder = Request::post(&target.path_and_query)
        .header(HOST, &target.authority)
        .header(CONTENT_TYPE, "application/json");
    if let Some(authorization) = &target.authorization {
        builder = builder.header(AUTHORIZATION, authorization);
    }
    let request = builder
        .body(Full::new(target.body.clone()))
        .map_err(bench_error)?;
    let started = Instant::now();
    let response = sender.send_request(request).await.map_err(bench_error)?;
    if !response.status().is_success() {
        return Err(bench_error(format!(
            "{} answered {}",
            target.authority,
            response.status()
        )));
    }
    let mut body = response.into_body();
    let mut scan = ContentEventScan::default();
    let mut first = None;
    while let Some(frame) = body.frame().await {
        let frame = frame.map_err(bench_error)?;
        if let (None, Some(data)) = (first, frame.data_ref())
            && scan.feed(data)
        {
            first = Some(started.elapsed());
        }
    }
    first.ok_or_else(|| bench_error("stream ended without a content event"))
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
