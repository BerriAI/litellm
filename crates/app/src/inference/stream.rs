//! Streaming through the commit point (design §8.3, §8.4, ADR-018): the events before the first
//! content event are held back, so a failure there stays a retryable attempt; after it, the stream
//! can only end, with the protocol's own error ending when the upstream fails. The call settles
//! on how the stream ended: complete, cut by the client, cut by the upstream, or stopped by a
//! plugin.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::stream::{self, BoxStream};
use jiff::Timestamp;
use litellm_domain::admission::models::ResolvedModel;
use litellm_domain::billing::{PartialEvidence, PartialReason, SafetyFactor, partial_usage};
use litellm_domain::continuity::Provenance;
use litellm_domain::guardrails::failure::GuardrailUnavailable;
use litellm_domain::ids::{DeploymentId, ModelGroupId};
use litellm_domain::router::commit::{CommitAction, CommitBuffer, EventKind};
use litellm_domain::router::continuation::{Emitted, disqualifying};
use litellm_domain::router::{ContinuityDomain, UpstreamErrorClass};
use litellm_domain::usage::event::ErrorClass;
use litellm_domain::usage::{Usage, UsageSource};
use litellm_ports::async_jobs::StreamedRun;
use litellm_ports::billing::SettleItem;
use litellm_ports::config::{DeploymentRow, ModelGroupRow};
use litellm_ports::plugin::ChunkView;
use litellm_ports::provider::{Protocol, StreamItem, UpstreamError};
use litellm_ports::telemetry::{RequestLabels, RequestOutcome, StatusClass};
use litellm_protocol::{Extra, Nullable, chat, sse};
use rust_decimal::Decimal;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::Instrument;

use super::attempt::{AttemptEnd, Produced, Served};
use super::continuation::{Carried, Continued, Cutoff, Identity, Join, Seam};
use super::pipeline::{CallPipeline, Frozen, Observed, plugin_error};
use super::settle::{
    Admitted, extra_tokens, failed_item, llm_detail, settle_with_retries, tokens_of,
};
use super::{CallEndpoint, CallResponse, ResponseBody};
use crate::admission::Ticket;
use crate::billing::{settle_item_mock, settle_item_partial_usage};
use crate::error::AppError;
use crate::guardrails::errors::guardrail_field;
use crate::guardrails::plugin::plugin_id;
use crate::guardrails::stream::StreamGuard;
use crate::identity::api_auth::ApiAuthentication;
use crate::plugins::{Hook, PluginChain};
use crate::router::{AttemptFailure, InFlight};

/// The SSE frames of a stream that has passed its commit point.
pub type ClientStream = BoxStream<'static, Bytes>;

/// A stream that ended because the upstream stopped to wait for the client's input (§8.18.6.8 item 6).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputStop {
    /// When the provider expires the run, when it says.
    pub expires_at: Option<Timestamp>,
    /// The usage the provider showed at the stop.
    pub observed_usage: Option<Value>,
}

/// Where a stream stopped: the deployment and group that served it.
pub struct Parking<'a> {
    pub deployment: DeploymentId,
    pub group: ModelGroupId,
    pub stop: &'a InputStop,
    /// The stream was cut (the client left, the upstream failed) and the run still runs upstream:
    /// it is handed over to be cancelled and settled from what the provider reports at its end.
    pub cut: bool,
}

/// The job row a stopped stream hands its operation over with, and when the wait for the client
/// ends.
pub struct ParkedRun {
    pub run: StreamedRun,
    pub abandon_at: Timestamp,
    pub observed_usage: Option<Value>,
    /// A job to ask to stop once the hand-over is committed.
    pub cancel_after: Option<(
        litellm_domain::jobs::JobKind,
        litellm_domain::managed::ManagedId,
    )>,
}

pub(super) type UpstreamStream<C> = BoxStream<'static, Result<StreamItem<C>, UpstreamError>>;

/// A comment line: no client parses it as an event, and it keeps an idle connection open.
pub(super) const KEEPALIVE_FRAME: &[u8] = b": keepalive\n\n";

/// What the commit point does with one chunk.
#[derive(Debug)]
pub enum Release<C> {
    /// Kept back until the first content event.
    Held,
    /// To send now: the held chunks followed by this one, or this one alone.
    Emit(Vec<C>),
    /// The upstream put an error event into the stream itself; `committed` says whether the client
    /// has already seen the stream.
    Failed { committed: bool },
    /// The stream is over; nothing more is sent.
    Closed,
}

/// The commit point of one attempt (§8.3), over the pure state machine of the domain.
pub struct Committer<E: CallEndpoint> {
    buffer: CommitBuffer,
    held: Vec<E::Chunk>,
}

impl<E: CallEndpoint> Committer<E> {
    pub fn new(buffer: CommitBuffer) -> Committer<E> {
        Committer {
            buffer,
            held: Vec::new(),
        }
    }

    pub fn push(&mut self, chunk: E::Chunk) -> Release<E::Chunk> {
        let kind = E::kind(&chunk);
        if kind == EventKind::Error {
            return Release::Failed {
                committed: self.fail(),
            };
        }
        match self.buffer.push(kind) {
            CommitAction::Buffer => {
                self.held.push(chunk);
                Release::Held
            }
            CommitAction::FlushAndEmit => {
                let mut out = std::mem::take(&mut self.held);
                out.push(chunk);
                Release::Emit(out)
            }
            CommitAction::Emit => Release::Emit(vec![chunk]),
            CommitAction::Drop => Release::Closed,
        }
    }

    /// The upstream ended normally: whatever is still held goes out with it (a stream that never
    /// carried content still shows its metadata and usage).
    pub fn finish(&mut self) -> Vec<E::Chunk> {
        match self.buffer.push(EventKind::Terminal) {
            CommitAction::FlushAndEmit => std::mem::take(&mut self.held),
            CommitAction::Buffer | CommitAction::Emit | CommitAction::Drop => Vec::new(),
        }
    }

    /// The upstream failed. Whether the client has already seen the stream: when it has not,
    /// the held events are dropped and the attempt can be retried.
    pub fn fail(&mut self) -> bool {
        self.buffer.push(EventKind::Error);
        self.held.clear();
        self.buffer.committed()
    }

    pub fn committed(&self) -> bool {
        self.buffer.committed()
    }

    pub fn held(&self) -> usize {
        self.held.len()
    }
}

/// How a stream ended, which decides how its call settles (§8.7.1).
#[derive(Debug)]
pub enum StreamOutcome {
    /// The upstream finished and reported its usage.
    Completed { usage: Usage },
    /// The client went away: the upstream is cancelled and the forwarded output settles on
    /// `PartialEvidence`.
    ClientCancelled { evidence: PartialEvidence },
    /// The upstream failed after the client had seen the stream.
    UpstreamFailedAfterCommit {
        evidence: PartialEvidence,
        error: UpstreamError,
    },
    /// The upstream stopped to wait for the client's input: nothing is settled, the operation is
    /// handed over to the job that waits for it.
    StoppedForInput { stop: InputStop },
    /// A plugin stopped the stream.
    PluginAborted {
        evidence: PartialEvidence,
        error: AppError,
    },
    /// The upstream failed before the commit point: the attempt is retryable and nothing was
    /// sent to the client.
    Rejected { error: UpstreamError },
}

/// Evidence of a cut stream: `forwarded_output` tokens went to the client (§8.7.1).
pub(super) fn evidence_of(
    observed_input: Option<u64>,
    forwarded_output: u64,
    reason: PartialReason,
) -> PartialEvidence {
    PartialEvidence {
        observed_input,
        forwarded_output,
        safety_factor: SafetyFactor::DEFAULT,
        reason,
    }
}

/// Asks an OpenAI-shaped upstream for usage in the stream; whether the client asked for it
/// itself (so that the usage chunk is only stripped when it did not).
pub fn inject_include_usage(req: &mut chat::Request) -> bool {
    let requested = req
        .stream_options
        .as_ref()
        .is_some_and(|options| options.include_usage == Some(true));
    req.stream_options
        .get_or_insert_with(|| chat::StreamOptions {
            include_usage: None,
            extra: Extra::new(),
        })
        .include_usage = Some(true);
    requested
}

/// The chunk without the usage the client did not ask for: the usage-only chunk disappears, a
/// usage figure riding on a content chunk is removed from it.
pub fn strip_usage_chunk(mut chunk: chat::Chunk) -> Option<chat::Chunk> {
    if chunk.usage.value().is_none() {
        return Some(chunk);
    }
    if chunk.choices.is_empty() {
        return None;
    }
    chunk.usage = Nullable::Absent;
    Some(chunk)
}

/// The error a stream ends with once the client has already seen it (§8.3): the protocol's own
/// in-stream error, and for chat no `[DONE]`, since the stream did not finish.
pub fn post_commit_error_frames(protocol: Protocol, e: &AppError) -> Vec<Bytes> {
    let fields = ErrorFields::of(e);
    let (name, body) = match protocol {
        Protocol::Messages => (
            Some("error"),
            json!({
                "type": "error",
                "error": fields.object(json!({ "type": fields.messages_kind, "message": fields.message })),
            }),
        ),
        Protocol::Responses => (
            Some("response.failed"),
            json!({
                "type": "response.failed",
                "response": {
                    "object": "response",
                    "status": "failed",
                    "error": fields.object(json!({ "code": fields.code, "message": fields.message })),
                },
            }),
        ),
        Protocol::GenerateContent => {
            let (code, status) = google_status(fields.kind);
            (
                None,
                json!({ "error": { "code": code, "message": fields.message, "status": status } }),
            )
        }
        Protocol::Chat
        | Protocol::TextCompletion
        | Protocol::Interactions
        | Protocol::A2a
        | Protocol::Embeddings
        | Protocol::ImageGeneration
        | Protocol::ImageEdit
        | Protocol::ImageVariation
        | Protocol::Transcription
        | Protocol::Translation
        | Protocol::Speech
        | Protocol::Moderations
        | Protocol::Rerank
        | Protocol::Ocr
        | Protocol::Decisions
        | Protocol::Extraction
        | Protocol::AssistantsRuns => (
            None,
            json!({
                "error": fields.object(json!({
                    "message": fields.message,
                    "type": fields.kind,
                    "param": null,
                    "code": fields.code,
                })),
            }),
        ),
    };
    let frame = sse::encode_event(name, &body.to_string()).unwrap_or_else(|_| {
        Bytes::from_static(b"data: {\"error\":{\"type\":\"server_error\"}}\n\n")
    });
    vec![frame]
}

/// The HTTP code and canonical status Google's error body carries for an OpenAI error type.
fn google_status(kind: &str) -> (u16, &'static str) {
    match kind {
        "invalid_request_error" => (400, "INVALID_ARGUMENT"),
        "authentication_error" => (401, "UNAUTHENTICATED"),
        "permission_error" => (403, "PERMISSION_DENIED"),
        "not_found_error" => (404, "NOT_FOUND"),
        "rate_limit_error" => (429, "RESOURCE_EXHAUSTED"),
        _ => (500, "INTERNAL"),
    }
}

struct ErrorFields {
    kind: &'static str,
    messages_kind: &'static str,
    code: String,
    message: String,
    guardrail: Option<Value>,
}

impl ErrorFields {
    fn object(&self, mut error: Value) -> Value {
        if let (Some(guardrail), Some(fields)) = (&self.guardrail, error.as_object_mut()) {
            fields.insert("guardrail".to_owned(), guardrail.clone());
        }
        error
    }

    fn of(e: &AppError) -> ErrorFields {
        match e {
            AppError::Upstream(error) | AppError::UpstreamFallbacksSkipped { error, .. } => {
                ErrorFields {
                    message: e.client_message(),
                    ..ErrorFields::upstream(error)
                }
            }
            AppError::Plugin(rejection) => ErrorFields {
                kind: "invalid_request_error",
                messages_kind: "invalid_request_error",
                code: match rejection {
                    crate::plugins::PluginRejection::Rejected { code, .. } => code.clone(),
                    crate::plugins::PluginRejection::RequiresReauthorization { .. } => {
                        "plugin_rejected".to_owned()
                    }
                },
                message: rejection.to_string(),
                guardrail: None,
            },
            AppError::GuardrailBlocked(blocked) => ErrorFields {
                kind: "guardrail_blocked",
                messages_kind: "invalid_request_error",
                code: "content_policy_violation".to_owned(),
                message: blocked.public_reason(),
                guardrail: Some(guardrail_field(blocked)),
            },
            AppError::GuardrailPipelineBlocked(blocked) => ErrorFields {
                kind: "guardrail_pipeline_error",
                messages_kind: "invalid_request_error",
                code: "guardrail_pipeline_blocked".to_owned(),
                message: blocked.message(),
                guardrail: None,
            },
            AppError::Platform(error) if error.status() < 500 => ErrorFields {
                kind: "invalid_request_error",
                messages_kind: "invalid_request_error",
                code: error.code().to_owned(),
                message: error.to_string(),
                guardrail: None,
            },
            AppError::Platform(error) => ErrorFields::server(error.code(), &error.to_string()),
            AppError::GuardrailUnavailable { .. } => ErrorFields::server(
                GuardrailUnavailable::CODE,
                "the guardrail check is temporarily unavailable",
            ),
            AppError::PluginAborted => ErrorFields::server("plugin_aborted", &e.to_string()),
            AppError::SettlementUnavailable => {
                ErrorFields::server("settlement_unavailable", &e.to_string())
            }
            AppError::SettlementUncertain => {
                ErrorFields::server("settlement_uncertain", &e.to_string())
            }
            AppError::Auth(_)
            | AppError::Control(_)
            | AppError::InvalidRequest { .. }
            | AppError::Admission(_)
            | AppError::ModelNotFound
            | AppError::NotFound
            | AppError::ResourceNotReady
            | AppError::JobNotCancellable
            | AppError::BackgroundRequiresStore
            | AppError::BackgroundCapacity
            | AppError::UnsupportedMediaType
            | AppError::ConversationNotSupported
            | AppError::ModelUnavailable { .. }
            | AppError::Routing(_)
            | AppError::Cancelled
            | AppError::Bridge(_)
            | AppError::BridgeUnavailable { .. }
            | AppError::PayloadTooLarge { .. }
            | AppError::PdfTooLargeForInlineExtraction { .. }
            | AppError::BodyTimeout
            | AppError::EdgeRateLimited { .. }
            | AppError::LimiterUnavailable
            | AppError::ShuttingDown
            | AppError::GuardrailProtocolUnsupported(_)
            | AppError::GuardrailModificationForbidden
            | AppError::GuardrailBind(_)
            | AppError::Internal(_) => {
                ErrorFields::server("internal_error", "the gateway could not finish the stream")
            }
        }
    }

    fn server(code: &str, message: &str) -> ErrorFields {
        ErrorFields {
            kind: "server_error",
            messages_kind: "api_error",
            code: code.to_owned(),
            message: message.to_owned(),
            guardrail: None,
        }
    }

    fn upstream(error: &UpstreamError) -> ErrorFields {
        let (kind, messages_kind) = match error.class {
            UpstreamErrorClass::RateLimited => ("rate_limit_error", "rate_limit_error"),
            UpstreamErrorClass::Overloaded => ("server_error", "overloaded_error"),
            UpstreamErrorClass::ContextWindow
            | UpstreamErrorClass::ContentPolicy
            | UpstreamErrorClass::BadRequest => ("invalid_request_error", "invalid_request_error"),
            UpstreamErrorClass::Auth
            | UpstreamErrorClass::PaymentRequired
            | UpstreamErrorClass::NotFound
            | UpstreamErrorClass::Timeout
            | UpstreamErrorClass::Server
            | UpstreamErrorClass::Connection => ("server_error", "api_error"),
        };
        ErrorFields {
            kind,
            messages_kind,
            code: format!("upstream_{}", error.class.name()),
            message: error.to_string(),
            guardrail: None,
        }
    }
}

/// A chunk of an upstream stream, as the commit point and the accounting see it.
pub(super) enum Step<C> {
    Chunks(Vec<C>),
    Ended,
    Failed(UpstreamError),
}

/// The upstream stream of one attempt with its commit point and the accounting of what was
/// forwarded.
pub(super) struct Feed<E: CallEndpoint> {
    upstream: UpstreamStream<E::Chunk>,
    committer: Committer<E>,
    client_usage: bool,
    pub(super) usage: Option<Usage>,
    pub(super) text: String,
    pub(super) units: u64,
    pub(super) observed_input: Option<u64>,
    /// The stop for input the stream announced, when it did.
    pub(super) stop: Option<InputStop>,
    ended: bool,
}

/// The failure of an upstream that put an error event of `class` into the stream itself.
fn in_band_error(class: UpstreamErrorClass) -> UpstreamError {
    UpstreamError {
        class,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: true,
    }
}

impl<E: CallEndpoint> Feed<E> {
    pub(super) fn new(upstream: UpstreamStream<E::Chunk>, client_usage: bool) -> Feed<E> {
        Feed {
            upstream,
            committer: Committer::new(CommitBuffer::default()),
            client_usage,
            usage: None,
            text: String::new(),
            units: 0,
            observed_input: None,
            stop: None,
            ended: false,
        }
    }

    /// The next chunks to send, the end of the stream, or its failure.
    pub(super) async fn next(&mut self) -> Step<E::Chunk> {
        loop {
            if self.ended {
                return Step::Ended;
            }
            match self.upstream.next().await {
                Some(Ok(StreamItem::Event(chunk))) => {
                    if let Some(step) = self.admit(chunk) {
                        return step;
                    }
                }
                Some(Ok(StreamItem::Usage(usage))) => self.usage = Some(usage),
                Some(Err(error)) => {
                    self.ended = true;
                    self.committer.fail();
                    return Step::Failed(error);
                }
                None => {
                    self.ended = true;
                    let held = self.committer.finish();
                    if !held.is_empty() {
                        self.account(&held);
                        return Step::Chunks(held);
                    }
                }
            }
        }
    }

    fn admit(&mut self, chunk: E::Chunk) -> Option<Step<E::Chunk>> {
        if let Some(stop) = E::input_stop(&chunk) {
            self.stop = Some(stop);
        }
        if let Some(input) = E::observed_input(&chunk) {
            self.observed_input = Some(input);
        }
        let class = E::in_band_error_class(&chunk);
        let chunk = if self.client_usage {
            chunk
        } else {
            E::strip_usage(chunk)?
        };
        match self.committer.push(chunk) {
            Release::Held | Release::Closed => None,
            Release::Emit(chunks) => {
                self.account(&chunks);
                Some(Step::Chunks(chunks))
            }
            Release::Failed { .. } => {
                self.ended = true;
                Some(Step::Failed(in_band_error(class)))
            }
        }
    }

    fn account(&mut self, chunks: &[E::Chunk]) {
        chunks.iter().for_each(|chunk| {
            E::generated_text(chunk, &mut self.text);
            self.units = self.units.saturating_add(E::forwarded_units(chunk));
        });
    }

    /// Reads the upstream up to the commit point: the chunks that open the client's stream, or
    /// the reason there is no stream. Nothing has been forwarded yet, so a cut here settles on
    /// no output.
    pub(super) async fn until_commit(
        &mut self,
        client: &CancellationToken,
        parent: &CancellationToken,
        plugin_stop: &CancellationToken,
        chain: &PluginChain,
    ) -> Result<Vec<E::Chunk>, Box<StreamOutcome>> {
        let step = tokio::select! {
            biased;
            () = client.cancelled() => {
                return Err(Box::new(StreamOutcome::ClientCancelled {
                    evidence: self.evidence(0, cancelled_by(parent)),
                }));
            }
            () = plugin_stop.cancelled() => {
                return Err(Box::new(StreamOutcome::PluginAborted {
                    evidence: self.evidence(0, PartialReason::PluginAborted),
                    error: stopped_by_plugin(chain).await,
                }));
            }
            step = self.next() => step,
        };
        match step {
            Step::Chunks(chunks) => Ok(chunks),
            Step::Ended => Ok(Vec::new()),
            Step::Failed(error) => Err(Box::new(StreamOutcome::Rejected { error })),
        }
    }

    pub(super) fn evidence(&self, forwarded_output: u64, reason: PartialReason) -> PartialEvidence {
        evidence_of(self.observed_input, forwarded_output, reason)
    }
}

/// Why an attempt before its commit point was cancelled: the client left (the call's own token), or
/// the attempt lost a hedged call.
fn cancelled_by(call: &CancellationToken) -> PartialReason {
    if call.is_cancelled() {
        PartialReason::ClientCancelled
    } else {
        PartialReason::HedgeLost
    }
}

/// The frames that end a stream that finished: the protocol's terminator, when it has one.
pub(super) fn done_frames<E: CallEndpoint>() -> Vec<Bytes> {
    E::DONE
        .map(|marker| vec![Bytes::from_static(marker)])
        .unwrap_or_default()
}

/// Wraps the opaque values of a chunk (thinking signatures) with the family that issued them
/// (§8.15); chunks without any pass untouched.
pub(super) fn wrap_chunk(
    sealer: &dyn litellm_ports::continuity::ProvenanceSealer,
    provenance: &litellm_domain::continuity::Provenance,
    data: String,
) -> String {
    if !data.contains("signature")
        && !data.contains("redacted_thinking")
        && !data.contains("encrypted_content")
    {
        return data;
    }
    let Ok(mut value) = serde_json::from_str::<Value>(&data) else {
        return data;
    };
    if super::continuity::wrap_response(sealer, provenance, &mut value) {
        value.to_string()
    } else {
        data
    }
}

/// The `type` of an event's data, which names the event in the protocols that name them.
fn event_type(data: &str) -> Option<String> {
    serde_json::from_str::<Value>(data)
        .ok()?
        .get("type")?
        .as_str()
        .map(str::to_owned)
}

/// Whether the stream stores its Response, so that its closing event goes out with the settlement.
fn persists<E: CallEndpoint>(run: &Run<E>) -> bool {
    run.f.meta.as_ref().is_some_and(|meta| meta.persists())
}

/// States what the guard's checks cost, per guardrail, for the settlement of the post operations.
fn state_guard_settlements<E: CallEndpoint>(f: &Frozen<E>, guard: Option<&StreamGuard>) {
    let Some(guard) = guard else {
        return;
    };
    for (guardrail, settlement) in guard.settlements() {
        f.chain
            .settlements()
            .put(&plugin_id(guardrail), Hook::PostCall, settlement);
    }
}

/// The error of a call whose upstream a blocking plugin stopped: that plugin's rejection.
pub(super) async fn stopped_by_plugin(chain: &PluginChain) -> AppError {
    chain
        .await_during()
        .await
        .map_or_else(plugin_error, |()| AppError::PluginAborted)
}

/// How many frames may wait for a slow client before the upstream is no longer read.
const CLIENT_BACKLOG: usize = 32;

/// Why an attempt's stream did not open: the upstream failed before the commit point (retryable
/// on another deployment), or the call ended (client left, plugin stopped it).
pub(super) enum Unopened {
    Rejected {
        error: UpstreamError,
        deployment: DeploymentId,
    },
    Ended(AppError),
}

impl From<Unopened> for AppError {
    fn from(unopened: Unopened) -> AppError {
        match unopened {
            Unopened::Rejected { error, .. } => AppError::Upstream(error),
            Unopened::Ended(error) => error,
        }
    }
}

/// What one part of a streamed, fanned-out call has shown so far: its usage when it reported
/// it, and the text it sent (the evidence of a part that was cut).
#[derive(Debug, Clone, Default)]
pub(super) struct PartState {
    pub(super) usage: Option<Usage>,
    pub(super) text: String,
}

/// The operations of the parts of a streamed call, and what each has shown; each settles on its own
/// operation (§8.7).
#[derive(Clone)]
pub(super) struct PartsLive {
    pub(super) admitted: Vec<Admitted>,
    pub(super) state: Arc<std::sync::Mutex<Vec<PartState>>>,
}

/// How an attempt that reached the upstream's stream stands, owned until it is settled.
pub(super) struct LiveAttempt {
    pub(super) ticket: Ticket,
    pub(super) admitted: Admitted,
    /// Absent for a mock, which never reached a deployment.
    pub(super) in_flight: Option<InFlight>,
    pub(super) mock: bool,
    pub(super) probe: bool,
    pub(super) deployment: DeploymentRow,
    pub(super) family: String,
    pub(super) fallback: bool,
    pub(super) started: Instant,
    pub(super) upstream_cancel: CancellationToken,
    /// The groups this call has been to, the attempt's own last.
    pub(super) path: Vec<ModelGroupId>,
    /// Set for a call whose parts were streamed side by side.
    pub(super) parts: Option<PartsLive>,
}

/// An attempt whose stream has passed its commit point: the chunks that open the client's
/// stream and the rest of the upstream behind them.
pub(super) struct StreamSuccess<E: CallEndpoint> {
    pub(super) live: LiveAttempt,
    pub(super) target: ResolvedModel,
    pub(super) feed: Feed<E>,
    pub(super) opening: Vec<E::Chunk>,
    pub(super) ttft: Duration,
}

/// How the settlement of a stream's attempt is decided.
enum Ending {
    /// A mock stream: whatever its end, it settles at zero (A.3.13.6).
    Mock,
    Completed(Usage),
    /// The upstream waits for the client's input: handed over, not settled.
    Stopped(InputStop),
    Partial(PartialEvidence),
    Failed(UpstreamError),
}

/// What an attempt cost, as settled.
struct Billed {
    usage: Usage,
    cost: Decimal,
}

/// An attempt that has been settled.
struct Spent {
    billed: Result<Billed, AppError>,
    failed: DeploymentId,
    path: Vec<ModelGroupId>,
    attempt: u16,
}

/// How the last attempt of a stream came out, for its closing frames and the request metrics.
struct Ended {
    completed: bool,
    client_left: bool,
    error: Option<AppError>,
    /// The closing events withheld until the settlement is confirmed.
    frames: Vec<Bytes>,
    ttft: Duration,
    upstream: Option<Duration>,
    cost: Decimal,
    carried: Carried,
    /// What the client was sent, for the request log; set only for a stream that ended whole.
    body: Option<Bytes>,
}

/// The frames a stream sent, kept for the request log while they fit the policy's body bound; over
/// the bound nothing is kept.
struct BodyCapture {
    buf: Vec<u8>,
    max: usize,
    over: bool,
}

impl BodyCapture {
    fn new(max: usize) -> BodyCapture {
        BodyCapture {
            buf: Vec::new(),
            max,
            over: false,
        }
    }

    fn push(&mut self, frame: &Bytes) {
        if self.over {
            return;
        }
        if self.buf.len().saturating_add(frame.len()) > self.max {
            self.over = true;
            self.buf = Vec::new();
            tracing::warn!(event = "request_log_stream_body_over_bound", max = self.max);
            crate::request_log::RequestLogContext::with_current(|log| {
                log.note_stream_body_over_bound();
            });
            return;
        }
        self.buf.extend_from_slice(frame);
    }

    fn finish(self) -> Option<Bytes> {
        (!self.over).then(|| Bytes::from(self.buf))
    }
}

impl StreamOutcome {
    fn ending(&self, mock: bool) -> Ending {
        if mock {
            return Ending::Mock;
        }
        match self {
            StreamOutcome::Completed { usage } => Ending::Completed(usage.clone()),
            StreamOutcome::StoppedForInput { stop } => Ending::Stopped(stop.clone()),
            StreamOutcome::ClientCancelled { evidence }
            | StreamOutcome::UpstreamFailedAfterCommit { evidence, .. }
            | StreamOutcome::PluginAborted { evidence, .. } => Ending::Partial(*evidence),
            StreamOutcome::Rejected { error } => Ending::Failed(error.clone()),
        }
    }

    /// The error the call ends with; `None` for a stream that finished and for a client that left.
    fn into_error(self) -> Option<AppError> {
        match self {
            StreamOutcome::Completed { .. }
            | StreamOutcome::StoppedForInput { .. }
            | StreamOutcome::ClientCancelled { .. } => None,
            StreamOutcome::UpstreamFailedAfterCommit { error, .. }
            | StreamOutcome::Rejected { error } => Some(AppError::Upstream(error)),
            StreamOutcome::PluginAborted { error, .. } => Some(error),
        }
    }
}

/// How the pump of a committed stream stopped.
enum End {
    Upstream,
    Cut(Cut),
}

/// Why a committed stream was cut.
enum Cut {
    Failed(UpstreamError),
    Client,
    Stopped(AppError),
}

/// The state of a committed stream, owned by the task that runs it.
struct Run<E: CallEndpoint> {
    f: Frozen<E>,
    live: LiveAttempt,
    target: ResolvedModel,
    feed: Feed<E>,
    provenance: Provenance,
    index: u64,
    tx: mpsc::Sender<Bytes>,
    labels: RequestLabels,
    ttft: Duration,
    /// What the client has been sent of the answer, across continuations.
    emitted: Emitted,
    /// The id and creation time the client's stream opened with.
    identity: Option<Identity>,
    /// Whether a chunk with the stream's usage has gone to the client.
    usage_seen: bool,
    /// How this attempt's chunks join the client's stream; none for the first attempt.
    join: Option<Join>,
    /// What the attempts before this one were settled at.
    carried: Carried,
    /// The continuations the stream has had.
    continuations: u8,
    /// The deployments the stream has been cut on or refused by.
    excluded: BTreeSet<DeploymentId>,
    /// The closing event of a stream whose Response is stored: withheld until the resource has
    /// committed with the settlement (§8.15).
    held: Option<E::Chunk>,
    /// The output items the stream has finished, kept for the Response a cut stream leaves.
    items: Vec<Value>,
    /// The frames sent so far, when the request log keeps bodies.
    body: Option<BodyCapture>,
    /// Checks the response text of the stream for the guardrails mounted for `post_call`.
    guard: Option<StreamGuard>,
    /// The frames of the opening chunks, checked before the response was returned.
    unsent: Vec<Bytes>,
    /// The closing event of a guarded stream that stores its Response, as the guard let it through.
    rewritten: Option<E::Chunk>,
}

/// What a stream that stores its Response closes with: the Response to save, the frames that
/// close the stream once the settlement is confirmed, and why it cannot.
struct StoredEnd<E: CallEndpoint> {
    response: Option<E::Resp>,
    frames: Vec<Bytes>,
    error: Option<AppError>,
}

/// Why a cut stream's Response is incomplete; only a stream the client or the upstream cut leaves
/// one (a plugin's verdict keeps its output out of the store).
fn incomplete_reason(reason: PartialReason) -> Option<&'static str> {
    match reason {
        PartialReason::ClientCancelled => Some("client_cancelled"),
        PartialReason::StreamInterrupted => Some("upstream_interrupted"),
        _ => None,
    }
}

impl<E: CallEndpoint> Run<E> {
    /// Takes note of a chunk that goes to the client.
    fn record(&mut self, chunk: &E::Chunk) {
        if self.identity.is_none() {
            self.identity = E::identity(chunk);
        }
        self.usage_seen |= E::carries_usage(chunk);
        if let Some(text) = E::answer_text(chunk) {
            self.emitted.text.push_str(text);
        }
        self.emitted.disqualified |= disqualifying(&E::delta_facts(chunk));
    }
}

/// Sends `frame`, unless the client is gone; whether it was sent.
async fn deliver(
    tx: &mpsc::Sender<Bytes>,
    cancel: &CancellationToken,
    stall: Duration,
    frame: Bytes,
) -> bool {
    tokio::select! {
        sent = tx.send(frame) => sent.is_ok(),
        () = cancel.cancelled() => false,
        () = tokio::time::sleep(stall) => false,
    }
}

impl<E: CallEndpoint, A: ApiAuthentication + 'static> CallPipeline<E, A> {
    /// Reads an attempt's stream up to the commit point (§8.3). Before it, a failure is a failed
    /// attempt like a non-streaming one (retryable, settled on its status) and a client that
    /// leaves cancels the upstream; at it, the attempt is returned open with the chunks that
    /// open the client's stream.
    pub(super) async fn stream_attempt(
        &self,
        f: &Frozen<E>,
        target: &ResolvedModel,
        upstream: UpstreamStream<E::Chunk>,
        live: LiveAttempt,
        cancel: &CancellationToken,
    ) -> Result<AttemptEnd<E>, AppError> {
        match self.open_stream(f, target, upstream, live, cancel).await {
            Ok(success) => Ok(AttemptEnd::Served(Served::Stream(Box::new(success)))),
            Err(Unopened::Rejected { error, deployment }) => {
                Ok(AttemptEnd::Failed { error, deployment })
            }
            Err(Unopened::Ended(error)) => Err(error),
        }
    }

    /// [`CallPipeline::stream_attempt`] without the attempt's wrapping: the open stream, or why
    /// there is none (the attempt is settled by then).
    pub(super) async fn open_stream(
        &self,
        f: &Frozen<E>,
        target: &ResolvedModel,
        upstream: UpstreamStream<E::Chunk>,
        mut live: LiveAttempt,
        cancel: &CancellationToken,
    ) -> Result<StreamSuccess<E>, Unopened> {
        let mut feed = Feed::<E>::new(upstream, f.client_usage);
        let reached = feed
            .until_commit(cancel, &f.cancel, &live.upstream_cancel, &f.chain)
            .await;
        let ttft = live.started.elapsed();
        if reached.is_ok() {
            live.admitted.first_token = Some(self.svc.clock.now());
        }
        let outcome = match reached {
            Ok(opening) => {
                return Ok(StreamSuccess {
                    live,
                    target: target.clone(),
                    feed,
                    opening,
                    ttft,
                });
            }
            Err(outcome) => *outcome,
        };
        drop(feed);
        let ending = outcome.ending(live.mock);
        let LiveAttempt {
            ticket,
            admitted,
            in_flight,
            probe,
            deployment,
            fallback,
            upstream_cancel,
            parts,
            ..
        } = live;
        upstream_cancel.cancel();
        let failure = match &outcome {
            StreamOutcome::Rejected { error } => Some(AttemptFailure {
                status: error.status,
                class: error.class,
            }),
            _ => None,
        };
        if failure.is_some() {
            self.report_attempt(f, target, in_flight, probe, ttft, 0, failure);
        } else {
            drop(in_flight);
        }
        if let Err(error) = self
            .settle_ending(
                f,
                target,
                (ticket, admitted, &deployment, fallback),
                ending,
                (parts, None),
            )
            .await
        {
            tracing::error!(event = "attempt_settlement_failed", %error);
        }
        match outcome {
            StreamOutcome::Rejected { error } => Err(Unopened::Rejected {
                error,
                deployment: deployment.id,
            }),
            other => Err(Unopened::Ended(
                other.into_error().unwrap_or(AppError::Cancelled),
            )),
        }
    }

    /// Hands the committed stream to the client: the response is returned at once and a task
    /// carries the stream, its settlement and its ending behind it.
    pub(super) async fn begin_stream(
        &self,
        f: Frozen<E>,
        row: &ModelGroupRow,
        success: StreamSuccess<E>,
        seen: &mut Observed,
    ) -> Result<CallResponse<E>, AppError> {
        let StreamSuccess {
            live,
            target,
            feed,
            opening,
            ttft,
        } = success;
        let mut headers = self.headers(
            &f,
            target.group,
            Some(live.deployment.id),
            live.fallback,
            &live.ticket,
            row,
        );
        headers.response_cost = None;
        let labels = RequestLabels {
            tenant: seen.tenant.clone(),
            ..self.labels(row, &live.deployment.provider)
        };
        seen.labels = Some(labels.clone());
        let provenance = Provenance {
            domain: ContinuityDomain::ProviderFamily(live.family.clone()),
            team: f.principal.team,
            issued_at_ms: u64::try_from(self.svc.clock.now().as_millisecond()).unwrap_or(0),
        };
        let log = crate::request_log::RequestLogContext::current();
        let (tx, rx) = mpsc::channel(CLIENT_BACKLOG);
        let guard = f.guardrails.take_stream_guard();
        let mut run = Run {
            f,
            live,
            target,
            feed,
            provenance,
            index: 0,
            tx,
            labels,
            ttft,
            emitted: Emitted::default(),
            identity: None,
            usage_seen: false,
            join: None,
            carried: Carried::default(),
            continuations: 0,
            excluded: BTreeSet::new(),
            held: None,
            items: Vec::new(),
            body: log
                .as_ref()
                .and_then(|log| log.body_budget())
                .map(BodyCapture::new),
            guard,
            unsent: Vec::new(),
            rewritten: None,
        };
        match Box::pin(self.frames_of(&mut run, opening)).await {
            Ok(frames) => run.unsent = frames,
            Err(error) => return Err(Box::pin(self.refuse_opening(run, error)).await),
        }
        let pipeline = CallPipeline::<E, A>::new(Arc::clone(&self.svc));
        // The settlement at the end of the stream runs on a task of its own, outside the request's
        // task-locals: it carries the request log context and holds the record open until the
        // stream has settled, a cut one included.
        if let Some(log) = &log {
            log.set_stream(true);
        }
        let hold = log
            .as_ref()
            .map(crate::request_log::RequestLogContext::hold_end);
        self.svc.tasks.spawn(
            async move {
                let work = pipeline.carry(run, Vec::new());
                match log {
                    Some(log) => log.scope(work).await,
                    None => work.await,
                }
                drop(hold);
            }
            .instrument(tracing::Span::current()),
        );
        Ok(CallResponse {
            status: 200,
            headers,
            body: ResponseBody::Stream(client_stream(rx)),
        })
    }

    /// Ends a call whose opening chunks were refused before any frame went out: the attempt is
    /// settled as aborted by a plugin and the call fails with the refusal's own status.
    async fn refuse_opening(&self, mut run: Run<E>, error: AppError) -> AppError {
        let outcome = self
            .outcome_of(&mut run, End::Cut(Cut::Stopped(error)))
            .await;
        let ending = outcome.ending(run.live.mock);
        let error = outcome.into_error().unwrap_or(AppError::Cancelled);
        drop(run.feed);
        state_guard_settlements(&run.f, run.guard.as_ref());
        self.settle_attempt(&run.f, &run.target, run.live, ending, None, None)
            .await;
        error
    }

    /// Runs a committed stream to its end and settles it.
    async fn carry(self, run: Run<E>, opening: Vec<E::Chunk>) {
        let mut next = Some((run, opening));
        while let Some((mut run, opening)) = next.take() {
            let end = self.pump(&mut run, opening).await;
            let outcome = self.outcome_of(&mut run, end).await;
            next = self.close_stream(run, outcome).await;
        }
    }

    async fn pump(&self, run: &mut Run<E>, opening: Vec<E::Chunk>) -> End {
        let every = run.f.keepalive;
        let stall = self.svc.cfg.stream_write_timeout;
        let mut due = every.map(|every| tokio::time::Instant::now() + every);
        let unsent = std::mem::take(&mut run.unsent);
        if !unsent.is_empty()
            && let Some(end) = self.send(run, unsent, &mut due).await
        {
            return end;
        }
        let opening = self.stitched(run, opening);
        if !opening.is_empty()
            && let Some(end) = self.forward(run, opening, &mut due).await
        {
            return end;
        }
        loop {
            let step = tokio::select! {
                biased;
                () = run.f.cancel.cancelled() => return End::Cut(Cut::Client),
                () = run.tx.closed() => return End::Cut(Cut::Client),
                () = run.live.upstream_cancel.cancelled() => {
                    return End::Cut(Cut::Stopped(stopped_by_plugin(&run.f.chain).await));
                }
                () = wait_until(due) => {
                    if !deliver(&run.tx, &run.f.cancel, stall, Bytes::from_static(KEEPALIVE_FRAME)).await {
                        return End::Cut(Cut::Client);
                    }
                    due = every.map(|every| tokio::time::Instant::now() + every);
                    continue;
                }
                step = run.feed.next() => step,
            };
            match step {
                Step::Chunks(chunks) => {
                    let chunks = self.stitched(run, chunks);
                    if let Some(end) = self.forward(run, chunks, &mut due).await {
                        return end;
                    }
                }
                Step::Ended => {
                    if let Some(end) = self.drain_seam(run, &mut due).await {
                        return end;
                    }
                    if let Some(end) = self.close_with_usage(run, &mut due).await {
                        return end;
                    }
                    if !persists(run)
                        && let Some(end) = self.finish_guard(run, &mut due).await
                    {
                        return end;
                    }
                    return match run.f.chain.await_during().await {
                        Ok(()) => End::Upstream,
                        Err(rejection) => End::Cut(Cut::Stopped(plugin_error(rejection))),
                    };
                }
                Step::Failed(error) => return End::Cut(Cut::Failed(error)),
            }
        }
    }

    /// The chunks of a continuation as the client's stream continues them (D46).
    fn stitched(&self, run: &mut Run<E>, chunks: Vec<E::Chunk>) -> Vec<E::Chunk> {
        let identity = run.identity.clone();
        let Some(join) = run.join.as_mut() else {
            return chunks;
        };
        let mut joined = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            if E::ends_text(&chunk) {
                let held = join.seam.flush();
                joined.extend(E::text_chunk(identity.as_ref(), &held).filter(|_| !held.is_empty()));
            }
            joined.extend(E::join(chunk, join));
        }
        joined
    }

    /// Sends the closing usage chunk to a client that asked for usage when the upstream reported it
    /// out of band, with the figure the ledger settles on; `Some` when the stream can go no further.
    async fn close_with_usage(
        &self,
        run: &mut Run<E>,
        due: &mut Option<tokio::time::Instant>,
    ) -> Option<End> {
        if !run.f.client_usage || run.usage_seen {
            return None;
        }
        let usage = run.feed.usage.as_ref()?;
        let chunk = E::usage_chunk(run.identity.as_ref(), usage)?;
        let chunks = self.stitched(run, vec![chunk]);
        self.forward(run, chunks, due).await
    }

    /// Sends the text a finished continuation still held; `Some` when the stream can go no further.
    async fn drain_seam(
        &self,
        run: &mut Run<E>,
        due: &mut Option<tokio::time::Instant>,
    ) -> Option<End> {
        let held = run.join.as_mut().map(|join| join.seam.flush())?;
        let chunk = E::text_chunk(run.identity.as_ref(), &held).filter(|_| !held.is_empty())?;
        self.forward(run, vec![chunk], due).await
    }

    /// Frames `chunks`, passes them through the plugins and sends them; `Some` when the stream
    /// can go no further.
    async fn forward(
        &self,
        run: &mut Run<E>,
        chunks: Vec<E::Chunk>,
        due: &mut Option<tokio::time::Instant>,
    ) -> Option<End> {
        let frames = match self.frames_of(run, chunks).await {
            Ok(frames) => frames,
            Err(error) => return Some(End::Cut(Cut::Stopped(error))),
        };
        self.send(run, frames, due).await
    }

    /// The frames of `chunks`, ready to send.
    async fn frames_of(
        &self,
        run: &mut Run<E>,
        chunks: Vec<E::Chunk>,
    ) -> Result<Vec<Bytes>, AppError> {
        chunks.iter().for_each(|chunk| run.record(chunk));
        let chunks = Self::withhold(run, chunks);
        self.encode(run, chunks).await
    }

    /// What the guard still holds once the upstream has finished, sent to the client; `Some`
    /// when the stream can go no further.
    async fn finish_guard(
        &self,
        run: &mut Run<E>,
        due: &mut Option<tokio::time::Instant>,
    ) -> Option<End> {
        let frames = match self.release_guard(run).await {
            Ok(frames) => frames,
            Err(error) => return Some(End::Cut(Cut::Stopped(error))),
        };
        self.send(run, frames, due).await
    }

    /// Sends `frames`; `Some` when the client is gone.
    async fn send(
        &self,
        run: &mut Run<E>,
        frames: Vec<Bytes>,
        due: &mut Option<tokio::time::Instant>,
    ) -> Option<End> {
        for frame in frames {
            if let Some(body) = run.body.as_mut() {
                body.push(&frame);
            }
            if !deliver(
                &run.tx,
                &run.f.cancel,
                self.svc.cfg.stream_write_timeout,
                frame,
            )
            .await
            {
                return Some(End::Cut(Cut::Client));
            }
        }
        if let (Some(at), Some(every)) = (due.as_mut(), run.f.keepalive) {
            *at = tokio::time::Instant::now() + every;
        }
        None
    }

    /// Keeps back the closing event of a stream whose Response is stored: it goes out after the
    /// resource has committed, with the settlement.
    fn withhold(run: &mut Run<E>, chunks: Vec<E::Chunk>) -> Vec<E::Chunk> {
        if !run.f.meta.as_ref().is_some_and(|meta| meta.persists()) {
            return chunks;
        }
        let (closing, rest): (Vec<_>, Vec<_>) = chunks
            .into_iter()
            .partition(|chunk| E::kind(chunk) == EventKind::Terminal);
        if let Some(last) = closing.into_iter().last() {
            run.held = Some(last);
        }
        rest
    }

    /// The SSE frames of `chunks`: stamped with the call's own identity, opaque values wrapped
    /// (§8.15), then each chunk through the `on_stream_chunk` plugins. A chunk a plugin rejects is
    /// not framed.
    async fn encode(
        &self,
        run: &mut Run<E>,
        chunks: Vec<E::Chunk>,
    ) -> Result<Vec<Bytes>, AppError> {
        let svc = &*self.svc;
        let mut frames = Vec::with_capacity(chunks.len());
        for mut chunk in chunks {
            if let Some(meta) = &run.f.meta {
                E::restamp_chunk(&mut chunk, meta);
            }
            let name = E::event_name(&chunk);
            let data =
                serde_json::to_string(&chunk).map_err(|_| AppError::Internal("chunk encoding"))?;
            match run.guard.as_mut() {
                None => {
                    let kept = run
                        .f
                        .meta
                        .as_ref()
                        .filter(|meta| meta.persists())
                        .and_then(|_| E::output_item(&chunk));
                    run.items.extend(kept);
                    let data = wrap_chunk(&*svc.sealer, &run.provenance, data);
                    frames.push(self.frame_data(run, name, data).await?);
                }
                Some(guard) => {
                    let released = guard
                        .push(Bytes::from(data))
                        .await
                        .map_err(|abort| run.f.guardrails.stream_abort_error(abort))?;
                    frames.extend(self.frame_released(run, released).await?);
                }
            }
        }
        Ok(frames)
    }

    /// What the guard still holds once the stream has finished, framed.
    async fn release_guard(&self, run: &mut Run<E>) -> Result<Vec<Bytes>, AppError> {
        let Some(guard) = run.guard.as_mut() else {
            return Ok(Vec::new());
        };
        let released = guard
            .finish()
            .await
            .map_err(|abort| run.f.guardrails.stream_abort_error(abort))?;
        self.frame_released(run, released).await
    }

    /// The frames of the chunks the guard let through, which are not the chunks that went in: it
    /// holds some back, releases them later and may add some. The event of each is the `type` the
    /// protocols that name events carry in their data.
    async fn frame_released(
        &self,
        run: &mut Run<E>,
        released: Vec<Bytes>,
    ) -> Result<Vec<Bytes>, AppError> {
        let named = matches!(E::PROTOCOL, Protocol::Messages | Protocol::Responses);
        let mut frames = Vec::with_capacity(released.len());
        for out in released {
            let data = std::str::from_utf8(&out)
                .map_err(|_| AppError::Internal("a guardrail produced an invalid chunk"))?
                .to_owned();
            let name = named.then(|| event_type(&data)).flatten();
            if persists(run) {
                self.keep_released(run, &data)?;
            }
            let data = wrap_chunk(&*self.svc.sealer, &run.provenance, data);
            frames.push(self.frame_data(run, name, data).await?);
        }
        Ok(frames)
    }

    /// Keeps what a guardrail let through for the Response the stream stores, so that text it
    /// masked is not stored as the upstream sent it.
    fn keep_released(&self, run: &mut Run<E>, data: &str) -> Result<(), AppError> {
        let chunk = E::chunk_from_data(data)
            .ok_or(AppError::Internal("a guardrail produced an invalid chunk"))?;
        run.items.extend(E::output_item(&chunk));
        if E::kind(&chunk) == EventKind::Terminal {
            run.rewritten = Some(chunk);
        }
        Ok(())
    }

    /// One chunk's data through the `on_stream_chunk` plugins, framed.
    async fn frame_data(
        &self,
        run: &mut Run<E>,
        name: Option<String>,
        mut data: String,
    ) -> Result<Bytes, AppError> {
        if !self.svc.plugins.is_empty() {
            let view = ChunkView {
                index: run.index,
                data: Bytes::from(data),
            };
            let out = run
                .f
                .chain
                .on_chunk(&run.f.view, view)
                .await
                .map_err(plugin_error)?;
            data = String::from_utf8(out.data.to_vec())
                .map_err(|_| AppError::Internal("a plugin produced an invalid chunk"))?;
        }
        run.index += 1;
        sse::encode_event(name.as_deref(), &data).map_err(|_| AppError::Internal("chunk framing"))
    }

    /// How the stream ended, with the evidence of what was forwarded when it was cut.
    async fn outcome_of(&self, run: &mut Run<E>, end: End) -> StreamOutcome {
        let cut = match end {
            End::Upstream => {
                if let Some(stop) = run.feed.stop.take() {
                    return StreamOutcome::StoppedForInput { stop };
                }
                return StreamOutcome::Completed {
                    usage: self.final_usage(run).await,
                };
            }
            End::Cut(cut) => cut,
        };
        let forwarded = if E::UNIT_BILLED {
            run.feed.units
        } else {
            self.count_text(std::mem::take(&mut run.feed.text)).await
        };
        let evidence = |reason| run.feed.evidence(forwarded, reason);
        match cut {
            Cut::Failed(error) => StreamOutcome::UpstreamFailedAfterCommit {
                evidence: evidence(PartialReason::StreamInterrupted),
                error,
            },
            Cut::Client => StreamOutcome::ClientCancelled {
                evidence: evidence(PartialReason::ClientCancelled),
            },
            Cut::Stopped(error) => StreamOutcome::PluginAborted {
                evidence: evidence(PartialReason::PluginAborted),
                error,
            },
        }
    }

    /// The usage a finished stream settles on: the upstream's own figures, and for an estimate
    /// (an upstream that reports no streamed usage) the admitted prompt and the counted output,
    /// since the adapter's estimate carries no figures (§8.7.1 `ContractEstimated`).
    async fn final_usage(&self, run: &mut Run<E>) -> Usage {
        let mut usage = run.feed.usage.take().unwrap_or_else(Usage::estimated);
        if usage.usage_source != UsageSource::Estimated {
            return usage;
        }
        if usage.prompt_total().unwrap_or(u64::MAX) == 0 {
            usage.input_uncached = run.f.input.uncached;
        }
        if usage.output_text == 0 && usage.output_reasoning == 0 {
            usage.output_text = self.count_text(std::mem::take(&mut run.feed.text)).await;
        }
        usage
    }

    /// Settles the attempt a stream ended on and ends the stream towards the client: the error
    /// ending first when the stream failed, the settlement, and for a finished stream its
    /// terminator only once the settlement is confirmed (ADR-020). A stream cut after plain text
    /// may go on at another deployment (D46): the cut attempt is settled first, then the next
    /// one is returned with the chunks that open it.
    async fn close_stream(
        &self,
        mut run: Run<E>,
        outcome: StreamOutcome,
    ) -> Option<(Run<E>, Vec<E::Chunk>)> {
        let ending = outcome.ending(run.live.mock);
        let (failure, cut) = match &outcome {
            StreamOutcome::UpstreamFailedAfterCommit { error, .. } => (
                Some(AttemptFailure {
                    status: error.status,
                    class: error.class,
                }),
                Some(error.class),
            ),
            _ => (None, None),
        };
        let completed = matches!(outcome, StreamOutcome::Completed { .. });
        let stopped = matches!(outcome, StreamOutcome::StoppedForInput { .. });
        let client_left = matches!(outcome, StreamOutcome::ClientCancelled { .. });
        let error = outcome.into_error();
        let StoredEnd {
            response,
            frames,
            error: unstored,
        } = self.stored_end(&mut run, &ending).await;
        if let Some(body) = run.body.as_mut()
            && (completed || stopped)
        {
            frames
                .iter()
                .chain(&done_frames::<E>())
                .for_each(|frame| body.push(frame));
        }
        drop(run.feed);
        let report = (completed || stopped || failure.is_some()).then_some((run.ttft, failure));
        let upstream = (!run.live.mock).then(|| run.live.started.elapsed());
        state_guard_settlements(&run.f, run.guard.as_ref());
        let spent = self
            .settle_attempt(&run.f, &run.target, run.live, ending, report, response)
            .await;
        if let (Some(class), Ok(billed)) = (cut, &spent.billed) {
            let carried = run.carried.plus(&billed.usage).plus_cost(billed.cost);
            let cutoff = Cutoff {
                emitted: &run.emitted,
                target: &run.target,
                failed: spent.failed,
                class,
                path: &spent.path,
                next_attempt: spent.attempt.saturating_add(1),
                continuations: run.continuations,
                excluded: run.excluded.clone(),
                client: &run.tx,
            };
            if let Some(Continued {
                success,
                prefill,
                excluded,
            }) = self.continue_stream(&run.f, cutoff).await
            {
                let join = Join {
                    seam: Seam::new(&prefill),
                    identity: run.identity.clone(),
                    prior: carried,
                };
                let StreamSuccess {
                    live,
                    target,
                    feed,
                    opening,
                    ttft,
                } = success;
                let next = Run {
                    live,
                    target,
                    feed,
                    ttft,
                    join: Some(join),
                    carried,
                    continuations: run.continuations.saturating_add(1),
                    excluded,
                    ..run
                };
                return Some((next, opening));
            }
        }
        let cost = spent
            .billed
            .as_ref()
            .map_or(Decimal::ZERO, |billed| billed.cost)
            .checked_add(run.carried.cost)
            .unwrap_or(Decimal::MAX);
        let ended = Ended {
            completed: (completed || stopped) && unstored.is_none(),
            client_left,
            error: error.or(unstored),
            frames,
            ttft: run.ttft,
            upstream,
            cost,
            carried: run.carried,
            body: run.body.take().and_then(BodyCapture::finish),
        };
        if completed && spent.billed.is_ok() {
            self.note_session(&run.f, run.target.group, &run.labels.model_group, cost);
        }
        self.end_stream(&run.f, &run.tx, &run.labels, ended, spent.billed)
            .await;
        None
    }

    /// The Response a stream that stores it leaves (§8.15): the one its closing event carried, or
    /// the incomplete one made of the items it finished when it was cut. The closing event itself
    /// is framed now and goes out once the settlement is confirmed.
    async fn stored_end(&self, run: &mut Run<E>, ending: &Ending) -> StoredEnd<E> {
        let nothing = |error| StoredEnd {
            response: None,
            frames: Vec::new(),
            error,
        };
        let Some(meta) = run.f.meta.clone().filter(|meta| meta.persists()) else {
            return nothing(None);
        };
        let held = run.held.take();
        let guarded = run.guard.is_some();
        let terminal = held
            .as_ref()
            .filter(|_| !guarded)
            .and_then(E::terminal_response);
        let finished = matches!(
            ending,
            Ending::Completed(_) | Ending::Mock | Ending::Stopped(_)
        );
        let mut frames = match held.filter(|_| finished) {
            Some(chunk) => match self.encode(run, vec![chunk]).await {
                Ok(frames) => frames,
                Err(error) => return nothing(Some(error)),
            },
            None => Vec::new(),
        };
        if finished {
            match self.release_guard(run).await {
                Ok(released) => frames.extend(released),
                Err(error) => return nothing(Some(error)),
            }
        }
        let terminal =
            terminal.or_else(|| run.rewritten.take().as_ref().and_then(E::terminal_response));
        let items = std::mem::take(&mut run.items);
        let partial = |reason: &str| E::partial_response(&run.f.req, &meta, items.clone(), reason);
        let resp = match (ending, terminal) {
            (Ending::Completed(_) | Ending::Mock, Some(resp)) => Some(resp),
            (Ending::Completed(_) | Ending::Mock, None) => partial("stream_ended_early"),
            (Ending::Partial(evidence), _) => incomplete_reason(evidence.reason).and_then(partial),
            (Ending::Stopped(_) | Ending::Failed(_), _) => None,
        };
        let Some(resp) = resp else {
            return StoredEnd {
                response: None,
                frames,
                error: None,
            };
        };
        match self.identified(&run.f, resp, Some(run.live.family.as_str())) {
            Ok(resp) => StoredEnd {
                response: Some(resp),
                frames,
                error: None,
            },
            Err(error) => nothing(Some(error)),
        }
    }

    /// Settles the attempt a stream ended on and reports its outcome to the router (`report` is
    /// the time to the first token and the failure, when the attempt says something about the
    /// deployment's health).
    async fn settle_attempt(
        &self,
        f: &Frozen<E>,
        target: &ResolvedModel,
        live: LiveAttempt,
        ending: Ending,
        report: Option<(Duration, Option<AttemptFailure>)>,
        stored: Option<E::Resp>,
    ) -> Spent {
        let LiveAttempt {
            mut ticket,
            admitted,
            in_flight,
            probe,
            deployment,
            fallback,
            started,
            upstream_cancel,
            path,
            parts,
            ..
        } = live;
        upstream_cancel.cancel();
        let attempt = admitted.key.attempt_index;
        self.record_plugin_settlements(f, &mut ticket, attempt);
        let served = matches!(ending, Ending::Completed(_));
        let billed = self
            .settle_ending(
                f,
                target,
                (ticket, admitted, &deployment, fallback),
                ending,
                (parts, stored),
            )
            .await;
        if let (true, Ok(billed)) = (served, &billed) {
            self.served_metrics(
                f,
                &deployment,
                &billed.usage,
                started.elapsed(),
                Some(billed.cost),
            );
        }
        match report {
            Some((ttft, failure)) => {
                let tokens = billed.as_ref().map_or(0, |billed| tokens_of(&billed.usage));
                self.report_attempt(f, target, in_flight, probe, ttft, tokens, failure);
            }
            None => drop(in_flight),
        }
        Spent {
            billed,
            failed: deployment.id,
            path,
            attempt,
        }
    }

    /// Writes the closing frames of a stream and records the request.
    async fn end_stream(
        &self,
        f: &Frozen<E>,
        tx: &mpsc::Sender<Bytes>,
        labels: &RequestLabels,
        mut ended: Ended,
        billed: Result<Billed, AppError>,
    ) {
        let settled = billed.is_ok();
        let captured = ended
            .body
            .take()
            .filter(|_| ended.completed && settled && ended.error.is_none());
        if let Some(body) = captured {
            crate::request_log::RequestLogContext::with_current(|log| {
                log.set_bodies(None, Some(body))
            });
        }
        if let Some(error) = &ended.error {
            let fields = ErrorFields::of(error);
            crate::request_log::RequestLogContext::with_current(|log| {
                log.set_error(&fields.code, &fields.message);
            });
        }
        let closing = match (&ended.error, &billed) {
            (Some(error), _) => post_commit_error_frames(E::PROTOCOL, error),
            (None, Ok(_)) if ended.completed => ended
                .frames
                .iter()
                .cloned()
                .chain(done_frames::<E>())
                .collect(),
            (None, Err(error)) if ended.completed => post_commit_error_frames(E::PROTOCOL, error),
            (None, _) => Vec::new(),
        };
        for frame in closing {
            if !deliver(tx, &f.cancel, self.svc.cfg.stream_write_timeout, frame).await {
                break;
            }
        }
        let usage = billed.map(|billed| billed.usage).unwrap_or_default();
        let status_class = if ended.completed && settled {
            StatusClass::Success
        } else if ended.client_left {
            StatusClass::Cancelled
        } else {
            StatusClass::ServerError
        };
        self.svc.metrics.request(
            labels,
            &RequestOutcome {
                status_class,
                e2e: f.started.elapsed(),
                upstream: ended.upstream,
                ttft: Some(ended.ttft),
                overhead: f
                    .started
                    .elapsed()
                    .saturating_sub(ended.upstream.unwrap_or_default()),
                tokens_in: usage
                    .input_uncached
                    .saturating_add(usage.cache_read)
                    .saturating_add(ended.carried.prompt),
                tokens_out: usage
                    .output_text
                    .saturating_add(usage.output_reasoning)
                    .saturating_add(ended.carried.output),
                cost: ended.cost,
                extra_tokens: extra_tokens(&usage).plus(ended.carried.extra_tokens),
            },
        );
    }

    /// Settles an attempt on how its stream ended. A settlement item that cannot be built still
    /// ends the ticket, as an attempt with no evidence (§8.7.1), so that nothing is left
    /// reserved (E-T21-1).
    async fn settle_ending(
        &self,
        f: &Frozen<E>,
        target: &ResolvedModel,
        (mut ticket, admitted, deployment, fallback): (Ticket, Admitted, &DeploymentRow, bool),
        ending: Ending,
        (parts, stored): (Option<PartsLive>, Option<E::Resp>),
    ) -> Result<Billed, AppError> {
        if let Ending::Stopped(stop) = &ending {
            return self
                .hand_over(f, target, (ticket, admitted, deployment, fallback), stop)
                .await;
        }
        if let (Ending::Partial(_), Some(meta), None) = (&ending, &f.meta, &parts) {
            let nothing = InputStop {
                expires_at: None,
                observed_usage: None,
            };
            let parking = Parking {
                deployment: deployment.id,
                group: target.group,
                stop: &nothing,
                cut: true,
            };
            if let Ok(Some(parked)) = E::parked(&self.svc, meta, &parking).await {
                return self.accept_parked(f, ticket, admitted, parked).await;
            }
        }
        let built = match &parts {
            Some(parts) => {
                self.parts_items(f, target, (admitted, deployment, fallback), parts, &ending)
                    .await
            }
            None => self
                .ending_item(f, target, admitted, deployment, fallback, &ending)
                .map(|(item, usage)| (vec![item], usage)),
        };
        let (items, usage) = match built {
            Ok(built) => built,
            Err(error) => {
                self.settle_cancelled(f, target, ticket, admitted, deployment, fallback)
                    .await;
                return Err(error);
            }
        };
        let cost = items.iter().fold(Decimal::ZERO, |sum, item| {
            sum.checked_add(item.cost.total.amount())
                .unwrap_or(Decimal::MAX)
        });
        let tokens = match ending {
            Ending::Failed(_) | Ending::Mock | Ending::Stopped(_) => 0,
            Ending::Completed(_) | Ending::Partial(_) => tokens_of(&usage),
        };
        let unsaved = match &stored {
            Some(resp) => {
                let produced = Produced {
                    op: admitted.op,
                    deployment: Some(deployment.id),
                    usage: &usage,
                };
                self.attach_effects(f, resp, &mut ticket, produced)
                    .await
                    .err()
            }
            None => None,
        };
        settle_with_retries(
            &*self.svc.admission,
            self.svc.cfg.settle_retries,
            ticket,
            items,
            tokens,
        )
        .await?;
        if parts.is_none() && matches!(ending, Ending::Completed(_)) {
            self.observe_prompt_cache(f, target.group, deployment, &usage);
        }
        match unsaved {
            Some(error) => Err(error),
            None => Ok(Billed { usage, cost }),
        }
    }

    /// The items of a call whose parts were streamed side by side: the root, which called nothing,
    /// and one for each part by what it showed. A part that reported its usage settles on it, a
    /// part that was cut on the evidence of the text it sent, a part that failed as failed, and a
    /// part whose end proves nothing stays for the evidence rules.
    async fn parts_items(
        &self,
        f: &Frozen<E>,
        target: &ResolvedModel,
        (admitted, deployment, fallback): (Admitted, &DeploymentRow, bool),
        parts: &PartsLive,
        ending: &Ending,
    ) -> Result<(Vec<SettleItem>, Usage), AppError> {
        let states = parts
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let captured = target.captured.as_deref();
        let mut items = vec![self.end_item(
            f,
            target,
            deployment,
            fallback,
            admitted,
            litellm_domain::billing::CallEnd::NotInvoked,
        )?];
        let mut total = Usage::default();
        let share = u64::try_from(states.len().max(1)).unwrap_or(1);
        for (part, state) in parts.admitted.iter().zip(&states) {
            let item = match (&state.usage, ending) {
                (Some(usage), _) => {
                    total = sum_usage(&total, usage);
                    self.completion_item(f, *part, deployment, target.group, usage, fallback)?
                }
                (None, Ending::Partial(evidence)) => {
                    let own = PartialEvidence {
                        observed_input: None,
                        forwarded_output: self.count_text(state.text.clone()).await,
                        ..*evidence
                    };
                    let usage = partial_usage(&own, f.input.uncached.div_ceil(share))
                        .map_err(|_| AppError::Internal("the partial evidence overflows"))?;
                    total = sum_usage(&total, &usage);
                    let pricing = self.pricing(f, part.event_at, deployment, captured);
                    let detail = llm_detail(
                        f.requested_group_id(),
                        target.group,
                        deployment.id,
                        &deployment.provider,
                        captured,
                        usage.clone(),
                    );
                    let mut item =
                        settle_item_partial_usage(part.op, own, usage, detail, &pricing.view())
                            .map_err(|_| AppError::Internal("the cut part cannot be settled"))?;
                    item.meta = self.event_meta(f, deployment, target.group, *part, fallback);
                    item
                }
                (None, Ending::Failed(error)) => {
                    let proven_zero = self.proven_zero(deployment, captured);
                    let pricing = self.pricing(f, part.event_at, deployment, captured);
                    let detail = llm_detail(
                        f.requested_group_id(),
                        target.group,
                        deployment.id,
                        &deployment.provider,
                        captured,
                        Usage::default(),
                    );
                    let mut item =
                        failed_item(part.op, error, &proven_zero, detail, &pricing.view())?;
                    item.meta = self.event_meta(f, deployment, target.group, *part, fallback);
                    item.meta.error = Some(ErrorClass::Upstream(error.class));
                    item
                }
                (None, _) => self.end_item(
                    f,
                    target,
                    deployment,
                    fallback,
                    *part,
                    litellm_domain::billing::CallEnd::NoEvidence,
                )?,
            };
            items.push(item);
        }
        Ok((items, total))
    }

    /// Hands the operation of a stream that stopped for the client's input over to the job that waits
    /// for it (§8.18.6.8 item 6): nothing is settled, and a stop that cannot be handed over leaves
    /// the operation for the evidence rules, never a settlement at zero.
    async fn hand_over(
        &self,
        f: &Frozen<E>,
        target: &ResolvedModel,
        (ticket, admitted, deployment, fallback): (Ticket, Admitted, &DeploymentRow, bool),
        stop: &InputStop,
    ) -> Result<Billed, AppError> {
        let parking = Parking {
            deployment: deployment.id,
            group: target.group,
            stop,
            cut: false,
        };
        let parked = match &f.meta {
            Some(meta) => E::parked(&self.svc, meta, &parking).await,
            None => Ok(None),
        };
        let parked = match parked {
            Ok(Some(parked)) => parked,
            Ok(None) => {
                self.settle_cancelled(f, target, ticket, admitted, deployment, fallback)
                    .await;
                return Err(AppError::Internal("the endpoint cannot hand over a stop"));
            }
            Err(error) => {
                self.settle_cancelled(f, target, ticket, admitted, deployment, fallback)
                    .await;
                return Err(error);
            }
        };
        self.accept_parked(f, ticket, admitted, parked).await
    }

    /// Commits the hand-over of `parked` and, when it asks, then asks its job to stop: a failed
    /// request to stop leaves the job open for the poller, which reaches the run itself.
    async fn accept_parked(
        &self,
        f: &Frozen<E>,
        ticket: Ticket,
        admitted: Admitted,
        parked: ParkedRun,
    ) -> Result<Billed, AppError> {
        let tokens = f.input.uncached.saturating_add(f.max_output);
        self.svc
            .admission
            .accept_stopped_run(
                ticket,
                &admitted.key,
                parked.run,
                parked.abandon_at,
                parked.observed_usage,
                tokens,
            )
            .await
            .map_err(AppError::Admission)?;
        if let Some((kind, job)) = parked.cancel_after
            && let Err(error) = self.svc.jobs.cancel(kind, job.as_str(), &f.principal).await
        {
            tracing::warn!(event = "handed_over_run_cancel_failed", %job, %error);
        }
        Ok(Billed {
            usage: Usage::default(),
            cost: Decimal::ZERO,
        })
    }

    fn ending_item(
        &self,
        f: &Frozen<E>,
        target: &ResolvedModel,
        admitted: Admitted,
        deployment: &DeploymentRow,
        fallback: bool,
        ending: &Ending,
    ) -> Result<(SettleItem, Usage), AppError> {
        let captured = target.captured.as_deref();
        let pricing = self.pricing(f, admitted.event_at, deployment, captured);
        let detail = |usage: Usage| {
            llm_detail(
                f.requested_group_id(),
                target.group,
                deployment.id,
                &deployment.provider,
                captured,
                usage,
            )
        };
        let (mut item, usage) = match ending {
            Ending::Stopped(_) => {
                return Err(AppError::Internal(
                    "a stream that stopped for input is handed over, not priced",
                ));
            }
            Ending::Mock => {
                let item = settle_item_mock(admitted.op, detail(Usage::default()), &pricing.view())
                    .map_err(|_| AppError::Internal("the mock stream cannot be settled"))?;
                (item, Usage::default())
            }
            Ending::Completed(usage) => (
                self.completion_item(f, admitted, deployment, target.group, usage, fallback)?,
                usage.clone(),
            ),
            Ending::Partial(evidence) => {
                let usage = match E::partial_usage(&f.req, evidence, f.input.uncached) {
                    Some(usage) => usage,
                    None => partial_usage(evidence, f.input.uncached)
                        .map_err(|_| AppError::Internal("the partial evidence overflows"))?,
                };
                let item = settle_item_partial_usage(
                    admitted.op,
                    *evidence,
                    usage.clone(),
                    detail(usage.clone()),
                    &pricing.view(),
                )
                .map_err(|_| AppError::Internal("the cut stream cannot be settled"))?;
                (item, usage)
            }
            Ending::Failed(error) => {
                let proven_zero = self.proven_zero(deployment, captured);
                let item = failed_item(
                    admitted.op,
                    error,
                    &proven_zero,
                    detail(Usage::default()),
                    &pricing.view(),
                )?;
                (item, Usage::default())
            }
        };
        item.meta = if matches!(ending, Ending::Mock) {
            Self::mock_meta(f, deployment, target.group)
        } else {
            self.event_meta(f, deployment, target.group, admitted, fallback)
        };
        if let Ending::Failed(error) = ending {
            item.meta.error = Some(ErrorClass::Upstream(error.class));
        }
        Ok((item, usage))
    }
}

/// Resolves at `due`; never when there is none.
pub(super) async fn wait_until(due: Option<tokio::time::Instant>) {
    match due {
        Some(at) => tokio::time::sleep_until(at).await,
        None => std::future::pending().await,
    }
}

/// The stream of the frames received on `rx`.
pub(super) fn client_stream(rx: mpsc::Receiver<Bytes>) -> ClientStream {
    stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|frame| (frame, rx))
    })
    .boxed()
}

/// The token and request counts of two usages added; the sum is an upstream figure only when both
/// are.
pub(super) fn sum_usage(left: &Usage, right: &Usage) -> Usage {
    Usage {
        input_uncached: left.input_uncached.saturating_add(right.input_uncached),
        cache_read: left.cache_read.saturating_add(right.cache_read),
        cache_write_5m: left.cache_write_5m.saturating_add(right.cache_write_5m),
        cache_write_1h: left.cache_write_1h.saturating_add(right.cache_write_1h),
        cache_write_12h: left.cache_write_12h.saturating_add(right.cache_write_12h),
        output_text: left.output_text.saturating_add(right.output_text),
        output_reasoning: left.output_reasoning.saturating_add(right.output_reasoning),
        requests: left.requests.saturating_add(right.requests),
        usage_source: if left.usage_source == UsageSource::Upstream
            && right.usage_source == UsageSource::Upstream
        {
            UsageSource::Upstream
        } else {
            UsageSource::Estimated
        },
        ..left.clone()
    }
}
