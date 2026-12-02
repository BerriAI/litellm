//! Offline replay harness (adr_010 §3-§4): loads a sample, serves its recorded exchanges from a
//! local upstream, and compares observed behavior with the approved expectation. Provider bytes
//! come only from recordings made by `ExchangeRecorder`; nothing here synthesizes a response.

use std::collections::BTreeMap;
use std::fmt;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{HeaderName, HeaderValue, StatusCode};
use axum::response::Response;
use bytes::{Bytes, BytesMut};
use futures_util::{StreamExt, stream};
use litellm_infra_http::record::{
    AttemptTag, ExchangeRecord, ExchangeRecorder, Frame, RecordedBody, decode_frames, redact_body,
};
use litellm_infra_http::{HttpClients, HttpConfig, OutboundClient, PoolKey, TlsProfile, UrlPolicy};
use rust_decimal::Decimal;
use serde::Deserialize;
use serde_json::Value;
use tokio::net::TcpListener;

use crate::SupportError;
use crate::faults::{Fault, FaultProxy, Window};

/// A sample may hold at most this many bytes (adr_010 §3).
pub const MAX_SAMPLE_BYTES: u64 = 8 * 1024 * 1024;

/// Recorded inter-frame gaps are divided by this, then capped, so replay keeps frame order
/// without the recorded wall-clock time.
const DELAY_COMPRESSION: u64 = 100;
const MAX_FRAME_DELAY: Duration = Duration::from_millis(2);

const HOP_BY_HOP: [&str; 4] = [
    "content-length",
    "transfer-encoding",
    "connection",
    "keep-alive",
];

fn fixture_error(message: impl Into<String>) -> SupportError {
    SupportError::Fixture(message.into())
}

/// A client allowed to reach loopback, for recording against local fixtures.
pub fn loopback_client() -> Result<OutboundClient, SupportError> {
    let net = "127.0.0.0/8"
        .parse()
        .map_err(|e| fixture_error(format!("loopback network: {e}")))?;
    HttpClients::new(HttpConfig::default())
        .and_then(|clients| {
            clients.client(
                PoolKey {
                    purpose: "replay-record".to_owned(),
                    origin: "http://127.0.0.1:0".to_owned(),
                    tls: TlsProfile::Default,
                    credential: None,
                },
                UrlPolicy::with_allowed(vec![net]),
            )
        })
        .map_err(|e| fixture_error(format!("loopback client: {e}")))
}

/// Sends `req` through `client` with the exchange recorded, and returns the status and the
/// whole response body.
pub async fn record_call(
    client: &OutboundClient,
    recorder: &ExchangeRecorder,
    tag: AttemptTag,
    req: axum::http::Request<Bytes>,
) -> Result<(u16, Bytes), SupportError> {
    let response = client
        .send_recorded(req, recorder.attach(tag))
        .await
        .map_err(|e| fixture_error(format!("recorded send: {e}")))?;
    let status = response.status.as_u16();
    let mut body = BytesMut::new();
    let mut chunks = Box::pin(response.into_stream());
    while let Some(chunk) = chunks.next().await {
        body.extend_from_slice(&chunk.map_err(|e| fixture_error(format!("recorded body: {e}")))?);
    }
    Ok((status, body.freeze()))
}

/// One recorded attempt: the head and the received frames.
#[derive(Debug, Clone)]
pub struct SampleExchange {
    /// Outbound request and response head.
    pub record: ExchangeRecord,
    /// Response body frames in arrival order.
    pub frames: Vec<Frame>,
}

/// The expected attempt sequence entry (F1).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExpectedAttempt {
    /// Attempt position.
    pub attempt_index: u32,
    /// Deployment the attempt went to.
    pub deployment: String,
    /// Upstream status of the attempt.
    pub status: u16,
}

/// The expected protocol error (F4).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExpectedError {
    /// Protocol error `type`.
    pub error_type: String,
    /// Protocol error `code`, when the protocol has one.
    pub code: Option<String>,
}

/// The expected settlement (F8).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExpectedSettlement {
    /// `settlement_basis`.
    pub basis: String,
    /// Stored evidence for `PartialEvidence` or the matched status for `ProvenZero`.
    pub evidence: Option<Value>,
}

/// The expected stream (F9 a, b, d, f).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExpectedStream {
    /// Event-type sequence with consecutive deltas of one type and index collapsed to `type+`.
    pub events: Vec<String>,
    /// Concatenated delta content per index, in order of first appearance.
    pub content: Vec<String>,
    /// The single terminal event; `None` when the stream must end without one.
    pub terminal: Option<String>,
}

/// The expected headers (F10).
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExpectedHeaders {
    /// `x-request-id` must be present.
    #[serde(default)]
    pub request_id: bool,
    /// Rate-limit headers must be present.
    #[serde(default)]
    pub rate_limit: bool,
}

/// The approved expectation of a sample (adr_010 O1); only the fields present are compared.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Expect {
    /// F3: HTTP status.
    pub status: u16,
    /// F1: attempt sequence.
    #[serde(default)]
    pub attempts: Vec<ExpectedAttempt>,
    /// F1: served model group.
    pub model_group: Option<String>,
    /// F1: `x-litellm-model-group`, `x-litellm-deployment`, `x-litellm-fallback`.
    #[serde(default)]
    pub routing_headers: BTreeMap<String, String>,
    /// F4: protocol error.
    pub error: Option<ExpectedError>,
    /// F5: response body.
    pub body: Option<Value>,
    /// F6: usage meters.
    pub usage: Option<BTreeMap<String, Value>>,
    /// F7: ledger cost as a decimal string.
    pub cost: Option<String>,
    /// F7: pinned price version.
    pub price_version: Option<String>,
    /// F8: settlement.
    pub settlement: Option<ExpectedSettlement>,
    /// F9: stream sequence.
    pub stream: Option<ExpectedStream>,
    /// F10: headers.
    #[serde(default)]
    pub headers: ExpectedHeaders,
}

/// A replay sample: the client request, the recorded exchanges and the approved expectation.
#[derive(Debug, Clone)]
pub struct Sample {
    /// `request.json`.
    pub request: Value,
    /// `exchange-<n>.json` and `.frames` pairs ordered by attempt index.
    pub exchanges: Vec<SampleExchange>,
    /// `expect.toml`.
    pub expect: Expect,
}

impl Sample {
    /// Loads a sample directory; refuses one larger than `MAX_SAMPLE_BYTES` or holding an
    /// exchange that never received a response head (a transport failure is replayed with
    /// `FaultProxy`, never with recorded bytes).
    pub fn load(path: &Path) -> Result<Sample, SupportError> {
        let mut total = 0u64;
        let mut heads = Vec::new();
        for entry in std::fs::read_dir(path)? {
            let entry = entry?;
            total += entry.metadata()?.len();
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with("exchange-") && name.ends_with(".json") {
                heads.push(entry.path());
            }
        }
        if total > MAX_SAMPLE_BYTES {
            return Err(fixture_error(format!(
                "sample {} exceeds {MAX_SAMPLE_BYTES} bytes",
                path.display()
            )));
        }
        let mut exchanges = heads
            .iter()
            .map(|head| load_exchange(head))
            .collect::<Result<Vec<_>, _>>()?;
        exchanges.sort_by_key(|exchange| exchange.record.attempt_index);
        let expect = toml::from_str(&std::fs::read_to_string(path.join("expect.toml"))?)
            .map_err(|e| fixture_error(format!("expect.toml: {e}")))?;
        Ok(Sample {
            request: crate::read_json(&path.join("request.json"))?,
            exchanges,
            expect,
        })
    }
}

fn load_exchange(head: &Path) -> Result<SampleExchange, SupportError> {
    let record: ExchangeRecord = serde_json::from_slice(&std::fs::read(head)?)?;
    if record.response.is_none() {
        return Err(fixture_error(format!(
            "{} has no response head",
            head.display()
        )));
    }
    let frames = decode_frames(&std::fs::read(head.with_extension("frames"))?)
        .map_err(|e| fixture_error(format!("{}: {e}", head.display())))?;
    Ok(SampleExchange { record, frames })
}

/// What a replay run got wrong.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ReplayFailure {
    /// Outbound requests that matched no unused recorded exchange, as `METHOD path`.
    pub unmatched: Vec<String>,
    /// Recorded exchanges no outbound request used, as `attempt <n> METHOD path`.
    pub unused: Vec<String>,
}

impl fmt::Display for ReplayFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "unmatched outbound requests: {:?}; unused recorded exchanges: {:?}",
            self.unmatched, self.unused
        )
    }
}

impl std::error::Error for ReplayFailure {}

struct Slot {
    exchange: SampleExchange,
    used: bool,
}

#[derive(Default)]
struct ReplayState {
    slots: Vec<Slot>,
    unmatched: Vec<String>,
}

type SharedState = Arc<Mutex<ReplayState>>;

/// A local upstream serving the recorded exchanges of a sample. An outbound request is matched
/// on `(method, path, canonical body)` against the exchanges not yet used (F2).
#[derive(Debug)]
pub struct ReplayUpstream {
    /// Base URL the gateway under test must send to.
    pub base_url: String,
    state: SharedState,
    task: tokio::task::JoinHandle<()>,
    _proxy: Option<FaultProxy>,
    finished: bool,
}

impl fmt::Debug for ReplayState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReplayState")
            .field("slots", &self.slots.len())
            .field("unmatched", &self.unmatched)
            .finish()
    }
}

impl ReplayUpstream {
    /// Serves `sample` on `127.0.0.1:0` until dropped.
    pub async fn start(sample: &Sample) -> Result<ReplayUpstream, SupportError> {
        Self::start_inner(sample, None).await
    }

    /// Serves `sample` behind a `FaultProxy` that injects `fault` into the connections of
    /// `window` and passes the rest through.
    pub async fn start_with_fault_in(
        sample: &Sample,
        fault: Fault,
        window: Window,
    ) -> Result<ReplayUpstream, SupportError> {
        Self::start_inner(sample, Some((fault, window))).await
    }

    /// Serves `sample` behind a `FaultProxy` injecting `fault`.
    pub async fn start_with_fault(
        sample: &Sample,
        fault: Fault,
    ) -> Result<ReplayUpstream, SupportError> {
        Self::start_inner(sample, Some((fault, Window::ALL))).await
    }

    async fn start_inner(
        sample: &Sample,
        fault: Option<(Fault, Window)>,
    ) -> Result<ReplayUpstream, SupportError> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let state: SharedState = Arc::new(Mutex::new(ReplayState {
            slots: sample
                .exchanges
                .iter()
                .map(|exchange| Slot {
                    exchange: exchange.clone(),
                    used: false,
                })
                .collect(),
            unmatched: Vec::new(),
        }));
        let app = Router::new()
            .fallback(serve_exchange)
            .with_state(Arc::clone(&state));
        let task = tokio::spawn(async move {
            if let Err(err) = axum::serve(listener, app).await {
                eprintln!("replay upstream stopped: {err}");
            }
        });
        let (proxy, served): (Option<FaultProxy>, SocketAddr) = match fault {
            Some((fault, window)) => {
                let proxy = FaultProxy::start_in(addr, fault, window).await?;
                let proxy_addr = proxy.addr();
                (Some(proxy), proxy_addr)
            }
            None => (None, addr),
        };
        Ok(ReplayUpstream {
            base_url: format!("http://{served}"),
            state,
            task,
            _proxy: proxy,
            finished: false,
        })
    }

    /// Ends the replay without the F2 check, for a test that already failed with its own `Err`
    /// so that this type does not replace that error with a panic.
    pub fn abandon(mut self) {
        self.finished = true;
    }

    /// Ends the replay: `Err` when an outbound request matched no recorded exchange, or a
    /// recorded exchange was never used.
    pub fn finish(mut self) -> Result<(), ReplayFailure> {
        self.finished = true;
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let failure = ReplayFailure {
            unmatched: state.unmatched.clone(),
            unused: state
                .slots
                .iter()
                .filter(|slot| !slot.used)
                .map(|slot| {
                    format!(
                        "attempt {} {} {}",
                        slot.exchange.record.attempt_index,
                        slot.exchange.record.request.method,
                        slot.exchange.record.request.path
                    )
                })
                .collect(),
        };
        if failure == ReplayFailure::default() {
            Ok(())
        } else {
            Err(failure)
        }
    }
}

impl Drop for ReplayUpstream {
    #[allow(clippy::panic)] // F2 must not pass silently: an unfinished replay fails its test
    fn drop(&mut self) {
        self.task.abort();
        if !self.finished && !std::thread::panicking() {
            panic!("ReplayUpstream dropped without finish(): F2 was not checked");
        }
    }
}

fn empty_response(status: StatusCode) -> Response {
    let mut response = Response::new(Body::empty());
    *response.status_mut() = status;
    response
}

async fn serve_exchange(State(state): State<SharedState>, req: Request) -> Response {
    let method = req.method().as_str().to_owned();
    let content_type = req
        .headers()
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    let path = req.uri().path().to_owned();
    let Ok(limit) = usize::try_from(MAX_SAMPLE_BYTES) else {
        return empty_response(StatusCode::INTERNAL_SERVER_ERROR);
    };
    let Ok(bytes) = axum::body::to_bytes(req.into_body(), limit).await else {
        return empty_response(StatusCode::BAD_REQUEST);
    };
    let body = RecordedBody::canonical(&redact_body(content_type.as_deref(), &bytes));
    let matched = {
        let mut state = state.lock().unwrap_or_else(PoisonError::into_inner);
        let slot = state.slots.iter_mut().find(|slot| {
            let request = &slot.exchange.record.request;
            !slot.used && request.method == method && request.path == path && request.body == body
        });
        match slot {
            Some(slot) => {
                slot.used = true;
                Some(slot.exchange.clone())
            }
            None => {
                state.unmatched.push(format!("{method} {path}"));
                None
            }
        }
    };
    match matched {
        Some(exchange) => recorded_response(exchange),
        None => empty_response(StatusCode::NOT_IMPLEMENTED),
    }
}

fn recorded_response(exchange: SampleExchange) -> Response {
    let Some(head) = exchange.record.response else {
        return empty_response(StatusCode::INTERNAL_SERVER_ERROR);
    };
    let Ok(status) = StatusCode::from_u16(head.status) else {
        return empty_response(StatusCode::INTERNAL_SERVER_ERROR);
    };
    let frames = exchange.frames;
    let gaps: Vec<Duration> = frames
        .iter()
        .scan(0u64, |previous, frame| {
            let gap = frame.offset_us.saturating_sub(*previous);
            *previous = frame.offset_us;
            Some(Duration::from_micros(gap / DELAY_COMPRESSION).min(MAX_FRAME_DELAY))
        })
        .collect();
    let body = Body::from_stream(stream::iter(frames.into_iter().zip(gaps)).then(
        |(frame, gap)| async move {
            tokio::time::sleep(gap).await;
            Ok::<_, std::convert::Infallible>(frame.bytes)
        },
    ));
    let mut response = Response::new(body);
    *response.status_mut() = status;
    for (name, value) in head.headers {
        if HOP_BY_HOP.contains(&name.as_str()) {
            continue;
        }
        if let (Ok(name), Ok(value)) = (
            HeaderName::from_bytes(name.as_bytes()),
            HeaderValue::from_str(&value),
        ) {
            response.headers_mut().append(name, value);
        }
    }
    response
}

/// One attempt of the observed attempt sequence (F1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObservedAttempt {
    /// Attempt position.
    pub attempt_index: u32,
    /// Deployment the attempt went to.
    pub deployment: String,
    /// Upstream status.
    pub status: u16,
}

/// A protocol error the client received (F4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObservedError {
    /// Protocol error `type`.
    pub error_type: String,
    /// Protocol error `code`.
    pub code: Option<String>,
}

/// The settlement read from the ledger (F8).
#[derive(Debug, Clone, PartialEq)]
pub struct ObservedSettlement {
    /// `settlement_basis`.
    pub basis: String,
    /// Stored evidence.
    pub evidence: Option<Value>,
}

/// One event of the response stream the client received (F9).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamEvent {
    /// Event type (`[DONE]` for the OpenAI sentinel).
    pub kind: String,
    /// Choice, content block or output item index.
    pub index: Option<u64>,
    /// Delta text; `Some` makes the event a delta.
    pub delta: Option<String>,
    /// Responses `sequence_number`.
    pub sequence_number: Option<u64>,
}

/// What a replay run observed.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Observed {
    /// HTTP status the client received.
    pub status: u16,
    /// Attempt sequence.
    pub attempts: Vec<ObservedAttempt>,
    /// Served model group.
    pub model_group: Option<String>,
    /// Response headers, names lowercase.
    pub headers: BTreeMap<String, String>,
    /// Protocol error.
    pub error: Option<ObservedError>,
    /// Parsed response body.
    pub body: Option<Value>,
    /// Ledger usage meters.
    pub usage: Option<BTreeMap<String, Value>>,
    /// Ledger cost.
    pub cost: Option<Decimal>,
    /// Price version of the ledger event.
    pub price_version: Option<String>,
    /// Ledger settlement.
    pub settlement: Option<ObservedSettlement>,
    /// Stream events in arrival order.
    pub events: Vec<StreamEvent>,
}

/// A difference between expectation and observation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mismatch {
    /// The comparison field of adr_010 §4 (`F1` to `F10`).
    pub field: &'static str,
    /// What differs.
    pub detail: String,
}

fn mismatch(field: &'static str, detail: impl Into<String>) -> Mismatch {
    Mismatch {
        field,
        detail: detail.into(),
    }
}

/// Compares `observed` with `expect` for F1 and F3 to F10 (F2 is enforced by `ReplayUpstream`).
pub fn compare(expect: &Expect, observed: &Observed) -> Vec<Mismatch> {
    [
        compare_routing(expect, observed),
        compare_status(expect, observed),
        compare_error(expect, observed),
        compare_structure(expect, observed),
        compare_usage(expect, observed),
        compare_cost(expect, observed),
        compare_settlement(expect, observed),
        compare_stream(expect, observed),
        compare_headers(expect, observed),
    ]
    .concat()
}

fn compare_routing(expect: &Expect, observed: &Observed) -> Vec<Mismatch> {
    let mut found = Vec::new();
    let sequence: Vec<(u32, &str, u16)> = observed
        .attempts
        .iter()
        .map(|a| (a.attempt_index, a.deployment.as_str(), a.status))
        .collect();
    let wanted: Vec<(u32, &str, u16)> = expect
        .attempts
        .iter()
        .map(|a| (a.attempt_index, a.deployment.as_str(), a.status))
        .collect();
    if !expect.attempts.is_empty() && sequence != wanted {
        found.push(mismatch(
            "F1",
            format!("attempts {sequence:?}, expected {wanted:?}"),
        ));
    }
    if expect.model_group.is_some() && expect.model_group != observed.model_group {
        found.push(mismatch(
            "F1",
            format!(
                "model group {:?}, expected {:?}",
                observed.model_group, expect.model_group
            ),
        ));
    }
    for (name, wanted) in &expect.routing_headers {
        let got = observed.headers.get(name);
        if got != Some(wanted) {
            found.push(mismatch(
                "F1",
                format!("header {name} is {got:?}, expected {wanted:?}"),
            ));
        }
    }
    found
}

fn compare_status(expect: &Expect, observed: &Observed) -> Vec<Mismatch> {
    if expect.status == observed.status {
        return Vec::new();
    }
    vec![mismatch(
        "F3",
        format!("status {}, expected {}", observed.status, expect.status),
    )]
}

fn compare_error(expect: &Expect, observed: &Observed) -> Vec<Mismatch> {
    let wanted = expect
        .error
        .as_ref()
        .map(|e| (e.error_type.as_str(), e.code.as_deref()));
    let got = observed
        .error
        .as_ref()
        .map(|e| (e.error_type.as_str(), e.code.as_deref()));
    if wanted == got {
        return Vec::new();
    }
    vec![mismatch(
        "F4",
        format!("error {got:?}, expected {wanted:?}"),
    )]
}

const TIME_KEYS: [&str; 7] = [
    "created",
    "created_at",
    "completed_at",
    "expires_at",
    "started_at",
    "failed_at",
    "cancelled_at",
];

enum Volatility {
    Compared,
    Ignored,
    TypeOnly,
}

/// The volatile list of adr_010 §4: `path` is the normalized path of the object holding `key`.
fn volatility(path: &str, key: &str, holder: &serde_json::Map<String, Value>) -> Volatility {
    let redacted_thinking = holder.get("type").and_then(Value::as_str) == Some("redacted_thinking");
    match key {
        "system_fingerprint" | "encrypted_content" | "signature" | "item_id" => Volatility::Ignored,
        "id" if path.is_empty() || path == "output[]" => Volatility::Ignored,
        "data" if redacted_thinking => Volatility::Ignored,
        "message" | "param" if path == "error" => Volatility::Ignored,
        _ if TIME_KEYS.contains(&key) => Volatility::TypeOnly,
        _ => Volatility::Compared,
    }
}

fn join(path: &str, key: &str) -> String {
    if path.is_empty() {
        key.to_owned()
    } else {
        format!("{path}.{key}")
    }
}

fn parsed_json_string(text: &str) -> Option<Value> {
    let trimmed = text.trim_start();
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        serde_json::from_str(text).ok()
    } else {
        None
    }
}

fn same_number(a: &serde_json::Number, b: &serde_json::Number) -> bool {
    a == b || (a.as_f64().is_some() && a.as_f64() == b.as_f64())
}

fn same_kind(a: &Value, b: &Value) -> bool {
    std::mem::discriminant(a) == std::mem::discriminant(b)
}

fn compare_values(path: &str, wanted: &Value, got: &Value, found: &mut Vec<Mismatch>) {
    match (wanted, got) {
        (Value::Object(wanted), Value::Object(got)) => {
            let keys: std::collections::BTreeSet<&String> =
                wanted.keys().chain(got.keys()).collect();
            for key in keys {
                if key == "obfuscation" {
                    continue;
                }
                let here = join(path, key);
                match (wanted.get(key), got.get(key)) {
                    (Some(w), Some(g)) => match volatility(path, key, wanted) {
                        Volatility::Compared => compare_values(&here, w, g, found),
                        Volatility::Ignored => {}
                        Volatility::TypeOnly if same_kind(w, g) => {}
                        Volatility::TypeOnly => {
                            found.push(mismatch("F5", format!("{here} changed type")));
                        }
                    },
                    (Some(_), None) => found.push(mismatch("F5", format!("{here} is missing"))),
                    (None, _) => found.push(mismatch("F5", format!("{here} is unexpected"))),
                }
            }
        }
        (Value::Array(wanted), Value::Array(got)) => {
            if wanted.len() != got.len() {
                found.push(mismatch(
                    "F5",
                    format!("{path} has {} items, expected {}", got.len(), wanted.len()),
                ));
            }
            let item = format!("{path}[]");
            for (w, g) in wanted.iter().zip(got) {
                compare_values(&item, w, g, found);
            }
        }
        (Value::String(w), Value::String(g)) if w != g => {
            match (parsed_json_string(w), parsed_json_string(g)) {
                (Some(w), Some(g)) => compare_values(path, &w, &g, found),
                _ => found.push(mismatch("F5", format!("{path} differs"))),
            }
        }
        (Value::Number(w), Value::Number(g)) if !same_number(w, g) => {
            found.push(mismatch("F5", format!("{path} differs")));
        }
        (w, g) if !same_kind(w, g) => found.push(mismatch("F5", format!("{path} changed type"))),
        _ => {}
    }
}

fn compare_structure(expect: &Expect, observed: &Observed) -> Vec<Mismatch> {
    let Some(wanted) = &expect.body else {
        return Vec::new();
    };
    let Some(got) = &observed.body else {
        return vec![mismatch("F5", "response has no JSON body")];
    };
    let mut found = Vec::new();
    compare_values("", wanted, got, &mut found);
    found
}

fn compare_usage(expect: &Expect, observed: &Observed) -> Vec<Mismatch> {
    let Some(wanted) = &expect.usage else {
        return Vec::new();
    };
    let Some(got) = &observed.usage else {
        return vec![mismatch("F6", "no usage observed")];
    };
    let meters: std::collections::BTreeSet<&String> = wanted.keys().chain(got.keys()).collect();
    meters
        .into_iter()
        .filter(|meter| wanted.get(*meter) != got.get(*meter))
        .map(|meter| {
            mismatch(
                "F6",
                format!(
                    "meter {meter} is {:?}, expected {:?}",
                    got.get(meter),
                    wanted.get(meter)
                ),
            )
        })
        .collect()
}

fn compare_cost(expect: &Expect, observed: &Observed) -> Vec<Mismatch> {
    let mut found = Vec::new();
    if let Some(wanted) = &expect.cost {
        match (wanted.parse::<Decimal>(), observed.cost) {
            (Ok(wanted), Some(got)) if wanted == got => {}
            (Ok(wanted), got) => {
                found.push(mismatch("F7", format!("cost {got:?}, expected {wanted}")));
            }
            (Err(_), _) => found.push(mismatch("F7", "expected cost is not a decimal")),
        }
    }
    if expect.price_version.is_some() && expect.price_version != observed.price_version {
        found.push(mismatch(
            "F7",
            format!(
                "price version {:?}, expected {:?}",
                observed.price_version, expect.price_version
            ),
        ));
    }
    let header_cost = observed
        .headers
        .get("x-litellm-response-cost")
        .map(|value| value.parse::<Decimal>());
    match (header_cost, observed.cost) {
        (Some(Ok(header)), Some(ledger)) if header != ledger => found.push(mismatch(
            "F7",
            format!("x-litellm-response-cost {header} differs from ledger {ledger}"),
        )),
        (Some(Err(_)), _) => found.push(mismatch("F7", "x-litellm-response-cost is not a decimal")),
        _ => {}
    }
    found
}

fn compare_settlement(expect: &Expect, observed: &Observed) -> Vec<Mismatch> {
    let Some(wanted) = &expect.settlement else {
        return Vec::new();
    };
    let Some(got) = &observed.settlement else {
        return vec![mismatch("F8", "no settlement observed")];
    };
    let mut found = Vec::new();
    if wanted.basis != got.basis {
        found.push(mismatch(
            "F8",
            format!("basis {}, expected {}", got.basis, wanted.basis),
        ));
    }
    if wanted.evidence.is_some() && wanted.evidence != got.evidence {
        found.push(mismatch("F8", "evidence differs"));
    }
    found
}

const TERMINAL_EVENTS: [&str; 6] = [
    "[DONE]",
    "message_stop",
    "error",
    "response.completed",
    "response.failed",
    "response.incomplete",
];

fn collapsed_sequence(events: &[StreamEvent]) -> Vec<String> {
    let mut sequence: Vec<String> = Vec::new();
    let mut previous: Option<(&str, Option<u64>)> = None;
    for event in events {
        let collapses = event.delta.is_some() && previous == Some((&event.kind, event.index));
        previous = event
            .delta
            .is_some()
            .then_some((event.kind.as_str(), event.index));
        if !collapses {
            sequence.push(if event.delta.is_some() {
                format!("{}+", event.kind)
            } else {
                event.kind.clone()
            });
        }
    }
    sequence
}

fn concatenated_content(events: &[StreamEvent]) -> Vec<String> {
    let mut order: Vec<Option<u64>> = Vec::new();
    let mut content: BTreeMap<Option<u64>, String> = BTreeMap::new();
    for event in events {
        if let Some(delta) = &event.delta {
            if !order.contains(&event.index) {
                order.push(event.index);
            }
            content.entry(event.index).or_default().push_str(delta);
        }
    }
    order
        .into_iter()
        .filter_map(|index| content.remove(&index))
        .collect()
}

fn compare_stream(expect: &Expect, observed: &Observed) -> Vec<Mismatch> {
    let Some(wanted) = &expect.stream else {
        return Vec::new();
    };
    let mut found = Vec::new();
    let sequence = collapsed_sequence(&observed.events);
    if sequence != wanted.events {
        found.push(mismatch(
            "F9",
            format!("event sequence {sequence:?}, expected {:?}", wanted.events),
        ));
    }
    let content = concatenated_content(&observed.events);
    if content != wanted.content {
        found.push(mismatch("F9", "delta content differs"));
    }
    let terminals: Vec<&str> = observed
        .events
        .iter()
        .map(|e| e.kind.as_str())
        .filter(|kind| TERMINAL_EVENTS.contains(kind))
        .collect();
    let last = observed.events.last().map(|e| e.kind.as_str());
    let terminal_ok = match &wanted.terminal {
        Some(kind) => terminals == [kind.as_str()] && last == Some(kind.as_str()),
        None => terminals.is_empty(),
    };
    if !terminal_ok {
        found.push(mismatch(
            "F9",
            format!(
                "terminal events {terminals:?}, expected {:?}",
                wanted.terminal
            ),
        ));
    }
    let numbers: Vec<u64> = observed
        .events
        .iter()
        .filter_map(|e| e.sequence_number)
        .collect();
    if numbers
        .iter()
        .copied()
        .ne(0..u64::try_from(numbers.len()).unwrap_or(0))
    {
        found.push(mismatch(
            "F9",
            "sequence_number does not count 0, 1, 2, ...",
        ));
    }
    found
}

fn compare_headers(expect: &Expect, observed: &Observed) -> Vec<Mismatch> {
    let mut found = Vec::new();
    if expect.headers.request_id && !observed.headers.contains_key("x-request-id") {
        found.push(mismatch("F10", "x-request-id is missing"));
    }
    if matches!(observed.status, 429 | 503) {
        let valid = observed
            .headers
            .get("retry-after")
            .is_some_and(|value| value.parse::<u64>().is_ok());
        if !valid {
            found.push(mismatch("F10", "Retry-After is not a non-negative integer"));
        }
    }
    if expect.headers.rate_limit
        && !observed
            .headers
            .keys()
            .any(|name| name.starts_with("x-ratelimit-"))
    {
        found.push(mismatch("F10", "rate-limit headers are missing"));
    }
    found
}
