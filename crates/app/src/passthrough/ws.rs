//! WebSocket passthrough (design §8.18.1 Session form, §8.18.3 B table, §8.18.9): an upgrade
//! request to a registered endpoint becomes a session between the client and the endpoint's
//! upstream. The session is judged before the client is accepted (caller authorized, route and
//! credential resolved, window 0 armed, upstream connected), holds one concurrency permit, and
//! bills in windows: each window is one operation armed before the upstream can bill anything
//! and settled in the transaction that arms the next. The usage of a window is read from the
//! upstream's own events (OpenAI `response.done`, Anthropic `message_stop`, Deepgram audio
//! seconds); what cannot be read is billed at the endpoint's declared bound, never at zero.

use std::net::IpAddr;
use std::sync::Arc;
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use litellm_domain::billing::{PartialReason, Slot};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::ids::{EventId, RequestId};
use litellm_domain::money::{Money, Quantity};
use litellm_domain::passthrough::headers::request_headers;
use litellm_domain::passthrough::route::{HttpMethod, suffix_of};
use litellm_domain::passthrough::usage::{
    Facts, Handler, ParseResult, StreamUsage, Unparsed, UsageParser, parser,
};
use litellm_domain::session::limits::{
    LimitHit, SessionLimits, SessionProgress, check, window_expired,
};
use litellm_domain::usage::ServiceUnit;
use litellm_ports::audit::{AuditEntry, AuditSink};
use litellm_ports::billing::OperationKey;
use litellm_ports::passthrough::{
    FaultKind, PassthroughSocketUpstream, SocketEvents, SocketMessage, SocketRequest, SocketSink,
    UpstreamFault, UpstreamScope, UpstreamSocket,
};
use litellm_ports::telemetry::ShapeLabel;
use litellm_ports::tenancy::AuditActorKind;
use litellm_protocol::realtime::ServerEvent;
use rust_decimal::Decimal;
use serde::Deserialize;
use serde_json::json;
use tokio::sync::mpsc;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use url::Url;

use super::forward::{Charge, End, Ledger};
use super::usage::{Rater, Sent};
use super::{
    Caller, PassthroughService, PassthroughTarget, UsageSpec, gateway_ids, invalid, upstream_error,
    upstream_url,
};
use crate::admission::{AdmissionShape, CallPlan, NotArmed, Ticket};
use crate::auth::Principal;
use crate::error::AppError;
use crate::inference::{CallAdmission, settle_with_retries, unique_keys};
use crate::session::{SESSION_LIMIT_CODE, realtime_usage};

const HANDSHAKE_STATUS: u16 = 101;
const SESSION_SHAPE: AdmissionShape = AdmissionShape {
    name: ShapeLabel::PassthroughSession,
    counts_rpm: true,
    counts_tpm: false,
    counts_concurrency: true,
    billable: false,
    checks_model_access: false,
};
const WINDOW_SHAPE: AdmissionShape = AdmissionShape {
    name: ShapeLabel::PassthroughWindow,
    counts_rpm: false,
    counts_tpm: false,
    counts_concurrency: false,
    billable: true,
    checks_model_access: false,
};

/// Settings of the WebSocket passthrough (`[passthrough.websocket]`, plan Task 27 wires them).
#[derive(Debug, Clone, Copy)]
pub struct SocketConfig {
    /// Total duration, idle time, turn count and window length: the limits of a realtime session.
    pub limits: SessionLimits,
    /// How long routing, the credential and the upstream handshake may take.
    pub connect_budget: Duration,
    /// The largest message either side may send (design §8.18.2: 15 MiB).
    pub max_message_bytes: usize,
    /// How long closing the upstream may take before it is dropped.
    pub close_grace: Duration,
}

impl Default for SocketConfig {
    fn default() -> SocketConfig {
        SocketConfig {
            limits: SessionLimits::default(),
            connect_budget: Duration::from_secs(30),
            max_message_bytes: 15 * 1024 * 1024,
            close_grace: Duration::from_secs(2),
        }
    }
}

pub struct SocketParts {
    pub service: Arc<PassthroughService>,
    pub upstream: Arc<dyn PassthroughSocketUpstream>,
    pub audit: Arc<dyn AuditSink>,
    pub cfg: SocketConfig,
}

pub struct PassthroughSockets {
    shared: Arc<SocketParts>,
}

/// Who asks for the session.
#[derive(Clone)]
pub enum SocketCaller {
    Keyed(Arc<Principal>),
    /// An endpoint that needs no key, from this address.
    Anonymous(IpAddr),
}

impl SocketCaller {
    fn view(&self) -> Caller<'_> {
        match self {
            SocketCaller::Keyed(principal) => Caller::Keyed(principal),
            SocketCaller::Anonymous(ip) => Caller::Anonymous(*ip),
        }
    }
}

/// The upgrade request as the session needs it.
pub struct SocketUpgrade {
    pub path: String,
    pub query: Option<String>,
    pub headers: Vec<(String, String)>,
    pub request_id: RequestId,
    /// Cancelled when the gateway shuts down.
    pub cancel: CancellationToken,
}

/// The client side of the connection as two channels the edge pumps. Text and binary stay
/// apart because the upstream protocols read them differently.
pub struct SocketClient {
    pub incoming: mpsc::Receiver<SocketMessage>,
    pub outgoing: mpsc::Sender<SocketMessage>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SocketEnd {
    ClientClosed,
    UpstreamEnded,
    Limit(LimitHit),
    /// The next window could not be admitted (budget or limits).
    NextWindowRefused,
    /// A frame of the client was refused.
    FrameRejected,
    Shutdown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SocketSummary {
    pub windows: u32,
    pub end: SocketEnd,
}

fn window_key(request_id: RequestId, part: u32) -> OperationKey {
    OperationKey {
        request_id,
        attempt_index: 0,
        part_index: part,
        slot: Slot::PRIMARY,
    }
}

fn error_frame(code: &str, message: &str) -> SocketMessage {
    SocketMessage::Text(
        json!({
            "type": "error",
            "error": {"type": "gateway_error", "code": code, "message": message},
        })
        .to_string(),
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Protocol {
    Realtime,
    Messages,
    Listen,
    Opaque,
}

#[derive(Deserialize)]
struct Tagged {
    #[serde(rename = "type")]
    kind: Option<String>,
}

#[derive(Default)]
struct Seen {
    started: bool,
    turn: Option<ParseResult>,
}

/// Reads the upstream's events of the open window.
struct Meter {
    protocol: Protocol,
    sent: Sent,
    handler: Option<&'static dyn UsageParser>,
    model: Result<Option<String>, Unparsed>,
    stream: Option<Box<dyn StreamUsage>>,
    billed_seconds: Decimal,
    metadata_seen: bool,
}

impl Meter {
    fn new(spec: &UsageSpec, sent: Sent) -> Meter {
        let (protocol, handler) = match spec {
            UsageSpec::Provider(h) => {
                let protocol = match h {
                    Handler::Openai => Protocol::Realtime,
                    Handler::Anthropic => Protocol::Messages,
                    Handler::DeepgramListen => Protocol::Listen,
                    _ => Protocol::Opaque,
                };
                (protocol, Some(parser(*h)))
            }
            UsageSpec::None | UsageSpec::Jsonpath(_) => (Protocol::Opaque, None),
        };
        let model = sent.exchange(HANDSHAKE_STATUS).query_param("model");
        let mut meter = Meter {
            protocol,
            sent,
            handler,
            model,
            stream: None,
            billed_seconds: Decimal::ZERO,
            metadata_seen: false,
        };
        if matches!(protocol, Protocol::Messages | Protocol::Listen) {
            meter.stream = meter.fresh();
        }
        meter
    }

    fn fresh(&self) -> Option<Box<dyn StreamUsage>> {
        self.handler
            .map(|h| h.stream(&self.sent.exchange(HANDSHAKE_STATUS)))
    }

    fn observe(&mut self, text: &str) -> Seen {
        let kind = serde_json::from_str::<Tagged>(text)
            .ok()
            .and_then(|tagged| tagged.kind);
        let kind = kind.as_deref();
        match self.protocol {
            Protocol::Realtime => match kind {
                Some("response.created") => Seen {
                    started: true,
                    turn: None,
                },
                Some("response.done") => Seen {
                    started: false,
                    turn: Some(self.realtime_turn(text)),
                },
                _ => Seen::default(),
            },
            Protocol::Messages => {
                if let Some(stream) = self.stream.as_mut() {
                    stream.frame(text.as_bytes());
                }
                match kind {
                    Some("message_start") => Seen {
                        started: true,
                        turn: None,
                    },
                    Some("message_stop") => Seen {
                        started: false,
                        turn: Some(self.take_turn()),
                    },
                    _ => Seen::default(),
                }
            }
            Protocol::Listen => {
                if let Some(stream) = self.stream.as_mut() {
                    stream.frame(text.as_bytes());
                }
                if kind == Some("Metadata") {
                    self.metadata_seen = true;
                }
                Seen::default()
            }
            Protocol::Opaque => Seen::default(),
        }
    }

    fn realtime_turn(&self, text: &str) -> ParseResult {
        let model = match &self.model {
            Ok(model) => model.clone(),
            Err(reason) => return ParseResult::Unparseable(*reason),
        };
        match serde_json::from_str::<ServerEvent>(text) {
            Ok(ServerEvent::ResponseDone(done)) => match done.response.usage.value() {
                Some(usage) => {
                    ParseResult::Authoritative(Facts::priced(model, realtime_usage(usage)))
                }
                None => ParseResult::Unparseable(Unparsed::UsageAbsent),
            },
            _ => ParseResult::Unparseable(Unparsed::UnknownShape),
        }
    }

    fn take_turn(&mut self) -> ParseResult {
        let fresh = self.fresh();
        match std::mem::replace(&mut self.stream, fresh) {
            Some(stream) => stream.finish(),
            None => ParseResult::Unparseable(Unparsed::UnknownShape),
        }
    }

    /// The audio seconds the upstream reported since the last window, as the usage of this one.
    fn take_seconds(&mut self) -> ParseResult {
        let confirmed = std::mem::take(&mut self.metadata_seen);
        let fresh = self.fresh();
        let Some(stream) = std::mem::replace(&mut self.stream, fresh) else {
            return ParseResult::Unparseable(Unparsed::UnknownShape);
        };
        let ParseResult::Authoritative(mut facts) = stream.finish() else {
            return ParseResult::Unparseable(Unparsed::UsageAbsent);
        };
        let total = facts
            .usage
            .service
            .get(&ServiceUnit::AudioInSeconds)
            .map(Quantity::value)
            .unwrap_or_default();
        let delta = total - self.billed_seconds;
        if delta < Decimal::ZERO {
            return ParseResult::Unparseable(Unparsed::UsageInvalid);
        }
        if delta.is_zero() {
            if !confirmed {
                return ParseResult::Unparseable(Unparsed::UsageAbsent);
            }
            facts.usage.service.remove(&ServiceUnit::AudioInSeconds);
            return ParseResult::Authoritative(facts);
        }
        match Quantity::new(delta) {
            Ok(quantity) => {
                self.billed_seconds = total;
                facts
                    .usage
                    .service
                    .insert(ServiceUnit::AudioInSeconds, quantity);
                ParseResult::Authoritative(facts)
            }
            Err(_) => ParseResult::Unparseable(Unparsed::UsageInvalid),
        }
    }

    fn partial(&self) -> Option<serde_json::Value> {
        self.stream
            .as_ref()
            .and_then(|stream| stream.partial())
            .and_then(|usage| serde_json::to_value(usage).ok())
    }
}

/// What the gateway holds for a keyed session: the permit and the open window.
struct Billing {
    principal: Arc<Principal>,
    admission: Arc<dyn CallAdmission>,
    version: PriceVersion,
    retries: u32,
    session: Option<Ticket>,
    ledger: Option<Ledger>,
    part: u32,
}

struct WindowState {
    opened: Instant,
    in_flight: bool,
    activity: bool,
    forwarded_out: u64,
}

impl WindowState {
    fn opened_now() -> WindowState {
        WindowState {
            opened: Instant::now(),
            in_flight: false,
            activity: false,
            forwarded_out: 0,
        }
    }
}

struct Live {
    caller: SocketCaller,
    target: Arc<PassthroughTarget>,
    request_id: RequestId,
    cancel: CancellationToken,
    billing: Option<Billing>,
    meter: Meter,
    window: WindowState,
    sink: Option<SocketSink>,
    events: Option<SocketEvents>,
    started: Instant,
    last_activity: Instant,
    settled: u32,
}

struct Prepared {
    url: Url,
    headers: litellm_domain::passthrough::headers::UpstreamHeaders,
    credential_query: Option<(String, litellm_util::secret::SecretValue)>,
    sent: Sent,
}

#[derive(Clone, Copy)]
enum Close {
    ClientGone,
    UpstreamEnded,
    Limit(LimitHit),
    Shutdown,
    Rejected,
}

impl Close {
    fn name(&self) -> &'static str {
        match self {
            Close::ClientGone => "client_gone",
            Close::UpstreamEnded => "upstream_ended",
            Close::Limit(hit) => hit.name(),
            Close::Shutdown => "shutdown",
            Close::Rejected => "frame_rejected",
        }
    }
}

enum Boundary {
    Turn(Box<ParseResult>),
    Timer,
    Close { close: Close, closed_here: bool },
}

impl PassthroughSockets {
    pub fn new(parts: SocketParts) -> PassthroughSockets {
        PassthroughSockets {
            shared: Arc::new(parts),
        }
    }

    pub fn max_message_bytes(&self) -> usize {
        self.shared.cfg.max_message_bytes
    }

    /// Judges the upgrade request of `caller` for `target` and opens the session: nothing of the
    /// client's is accepted before this returns. A refusal leaves nothing reserved.
    pub async fn open(
        &self,
        caller: SocketCaller,
        target: Arc<PassthroughTarget>,
        upgrade: SocketUpgrade,
    ) -> Result<OpenSocket, AppError> {
        let service = &*self.shared.service;
        if !target.allow_streaming {
            return Err(invalid(
                "websocket sessions are not enabled for this endpoint",
            ));
        }
        let suffix = suffix_of(&target.route, &upgrade.path).map_err(|_| AppError::NotFound)?;
        service.authorize(&caller.view(), &target).await?;
        let prepared = self.prepare(&target, &upgrade, suffix).await?;
        let billing = match &caller {
            SocketCaller::Keyed(principal) => {
                Some(self.begin(principal, &target, upgrade.request_id).await?)
            }
            SocketCaller::Anonymous(_) => None,
        };
        let Prepared {
            url,
            headers,
            credential_query,
            sent,
        } = prepared;
        let request = SocketRequest {
            url,
            headers,
            credential_query,
            scope: if target.org.is_some() {
                UpstreamScope::Org
            } else {
                UpstreamScope::Global
            },
            endpoint: target.id,
            max_message_bytes: self.shared.cfg.max_message_bytes,
        };
        let connected = self.connect(request, &upgrade.cancel).await;
        let UpstreamSocket { sink, events } = match connected {
            Ok(socket) => socket,
            Err(error) => {
                if let Some(billing) = billing {
                    unused(billing, &target).await;
                }
                return Err(error);
            }
        };
        tracing::info!(event = "passthrough_socket_open", endpoint = %target.id, request_id = %upgrade.request_id);
        let live = Live {
            caller,
            meter: Meter::new(&target.usage, sent),
            target,
            request_id: upgrade.request_id,
            cancel: upgrade.cancel,
            billing,
            window: WindowState::opened_now(),
            sink: Some(sink),
            events: Some(events),
            started: Instant::now(),
            last_activity: Instant::now(),
            settled: 0,
        };
        Ok(OpenSocket {
            shared: Arc::clone(&self.shared),
            live: Some(Box::new(live)),
        })
    }

    async fn connect(
        &self,
        request: SocketRequest,
        cancel: &CancellationToken,
    ) -> Result<UpstreamSocket, AppError> {
        tokio::select! {
            result = tokio::time::timeout(
                self.shared.cfg.connect_budget,
                self.shared.upstream.connect(request),
            ) => match result {
                Ok(Ok(socket)) => Ok(socket),
                Ok(Err(fault)) => Err(upstream_error(fault)),
                Err(_) => Err(upstream_error(UpstreamFault {
                    kind: FaultKind::Timeout,
                    sent: false,
                })),
            },
            () = cancel.cancelled() => Err(AppError::Cancelled),
        }
    }

    async fn prepare(
        &self,
        target: &PassthroughTarget,
        upgrade: &SocketUpgrade,
        suffix: &str,
    ) -> Result<Prepared, AppError> {
        let query = upgrade.query.as_deref().map(str::as_bytes);
        if !gateway_ids(suffix.as_bytes()).is_empty()
            || query.is_some_and(|q| !gateway_ids(q).is_empty())
        {
            return Err(invalid(
                "a websocket session does not carry managed resource ids",
            ));
        }
        let super::Injected {
            headers: injected,
            query: credential_query,
            signer,
        } = self.shared.service.injected(target).await?;
        if signer.is_some() {
            return Err(AppError::Internal(
                "a websocket session cannot carry a signed request",
            ));
        }
        let skip = credential_query.as_ref().map(|(name, _)| name.as_str());
        let mut url = upstream_url(&target.base, suffix.as_bytes(), query, skip)?;
        let scheme = match url.scheme() {
            "http" | "ws" => "ws",
            "https" | "wss" => "wss",
            _ => {
                return Err(AppError::Internal(
                    "the endpoint target is not a web address",
                ));
            }
        };
        url.set_scheme(scheme)
            .map_err(|()| AppError::Internal("the endpoint target cannot be a websocket"))?;
        let headers = request_headers(
            &upgrade.headers,
            &target.provider_headers,
            &target.allowed_headers,
            &injected,
            0,
        );
        let sent = Sent::new(
            HttpMethod::Get,
            &url,
            &upgrade.headers,
            &bytes::Bytes::new(),
        );
        Ok(Prepared {
            url,
            headers,
            credential_query,
            sent,
        })
    }

    /// Takes the session's permit and arms window 0, in that order, before the upstream is
    /// connected: the upstream never connects without a committed intent to bill.
    async fn begin(
        &self,
        principal: &Arc<Principal>,
        target: &PassthroughTarget,
        request_id: RequestId,
    ) -> Result<Billing, AppError> {
        let service = &*self.shared.service;
        let version = service.version()?;
        let admission = Arc::clone(&service.p.admission);
        let retries = service.p.cfg.settle_retries;
        let first = window_key(request_id, 0);
        let session_plan = CallPlan {
            ops: Vec::new(),
            ..service.plan(
                target,
                first,
                version,
                service.p.clock.now(),
                Vec::new(),
                None,
            )
        };
        let session = admission
            .admit(principal, SESSION_SHAPE, session_plan)
            .await?;
        let window_plan = service.plan(
            target,
            first,
            version,
            service.p.clock.now(),
            Vec::new(),
            None,
        );
        let ticket = match admission.arm(principal, WINDOW_SHAPE, window_plan).await {
            Ok(ticket) => ticket,
            Err(failure) => {
                release_session(&*admission, retries, session).await;
                return Err(failure.into());
            }
        };
        let mut billing = Billing {
            principal: Arc::clone(principal),
            admission,
            version,
            retries,
            session: Some(session),
            ledger: None,
            part: 0,
        };
        match ledger_of(&billing, target, request_id, ticket, 0).await {
            Ok(ledger) => {
                billing.ledger = Some(ledger);
                Ok(billing)
            }
            Err(error) => {
                release_session(&*billing.admission, retries, billing.session.take()).await;
                Err(error)
            }
        }
    }
}

async fn ledger_of(
    billing: &Billing,
    target: &PassthroughTarget,
    request_id: RequestId,
    ticket: Ticket,
    part: u32,
) -> Result<Ledger, AppError> {
    let key = window_key(request_id, part);
    let Some(op) = ticket.operations().iter().find(|op| op.key == key).cloned() else {
        billing.admission.abandon(ticket).await;
        return Err(AppError::Internal("the window operation was not admitted"));
    };
    Ok(Ledger {
        admission: Arc::clone(&billing.admission),
        ticket,
        op,
        version: billing.version,
        endpoint: target.id,
        retries: billing.retries,
        derived: None,
    })
}

async fn release_session(
    admission: &dyn CallAdmission,
    retries: u32,
    session: impl Into<Option<Ticket>>,
) {
    let Some(ticket) = session.into() else {
        return;
    };
    if let Err(error) = settle_with_retries(admission, retries, ticket, Vec::new(), 0).await {
        tracing::error!(event = "passthrough_socket_permit_release_failed", %error);
    }
}

/// A session that was armed and never used: window 0 settles as not invoked and the permit
/// goes back.
async fn unused(mut billing: Billing, target: &PassthroughTarget) {
    if let Some(ledger) = billing.ledger.take() {
        ledger
            .settle(End::NotInvoked, Charge::Flat(Money::ZERO))
            .await;
    }
    release_session(&*billing.admission, billing.retries, billing.session.take()).await;
    tracing::debug!(event = "passthrough_socket_not_opened", endpoint = %target.id);
}

/// An accepted session: everything `open` resolved and acquired. Dropped without `run`, the
/// session closes the upstream and settles window 0 as not invoked.
pub struct OpenSocket {
    shared: Arc<SocketParts>,
    live: Option<Box<Live>>,
}

impl OpenSocket {
    pub async fn run(mut self, mut client: SocketClient) -> SocketSummary {
        let Some(live) = self.live.take() else {
            return SocketSummary {
                windows: 0,
                end: SocketEnd::ClientClosed,
            };
        };
        let mut driver = Driver {
            shared: Arc::clone(&self.shared),
            live: *live,
            out: client.outgoing.clone(),
        };
        let mut events = driver
            .live
            .events
            .take()
            .unwrap_or_else(|| futures_util::stream::empty().boxed());
        let cancel = driver.live.cancel.clone();
        let end = loop {
            let wake = driver.next_wake();
            let ended = tokio::select! {
                biased;
                () = cancel.cancelled() => Some(driver.finish(Close::Shutdown).await),
                frame = client.incoming.recv() => match frame {
                    None => Some(driver.finish(Close::ClientGone).await),
                    Some(frame) => driver.on_client(frame).await,
                },
                event = events.next() => match event {
                    None | Some(Err(_)) => Some(driver.finish(Close::UpstreamEnded).await),
                    Some(Ok(message)) => driver.on_upstream(message).await,
                },
                () = tokio::time::sleep_until(wake) => driver.on_timer().await,
            };
            if let Some(end) = ended {
                break end;
            }
        };
        SocketSummary {
            windows: driver.live.settled,
            end,
        }
    }
}

impl Drop for OpenSocket {
    fn drop(&mut self) {
        let Some(live) = self.live.take() else {
            return;
        };
        if tokio::runtime::Handle::try_current().is_err() {
            return;
        }
        let shared = Arc::clone(&self.shared);
        let tasks = shared.service.p.tasks.clone();
        tasks.spawn(async move {
            let (out, _) = mpsc::channel(1);
            let mut driver = Driver {
                shared,
                live: *live,
                out,
            };
            driver.finish(Close::ClientGone).await;
        });
    }
}

struct Driver {
    shared: Arc<SocketParts>,
    live: Live,
    out: mpsc::Sender<SocketMessage>,
}

impl Driver {
    fn limits(&self) -> SessionLimits {
        self.shared.cfg.limits
    }

    fn progress(&self) -> SessionProgress {
        SessionProgress {
            elapsed: self.live.started.elapsed(),
            idle: self.live.last_activity.elapsed(),
            turns: self.live.settled,
        }
    }

    fn next_wake(&self) -> Instant {
        let limits = self.limits();
        let total = self.live.started + limits.max_total;
        let idle = self.live.last_activity + limits.idle;
        let window = match (&self.live.billing, self.live.window.in_flight) {
            (Some(_), false) => self.live.window.opened + limits.max_turn_window,
            _ => total,
        };
        total.min(idle).min(window)
    }

    async fn on_timer(&mut self) -> Option<SocketEnd> {
        if let Some(hit) = check(&self.limits(), &self.progress()) {
            return Some(self.finish(Close::Limit(hit)).await);
        }
        let age = self.live.window.opened.elapsed();
        if self.live.billing.is_none()
            || self.live.window.in_flight
            || !window_expired(&self.limits(), age)
        {
            return None;
        }
        self.boundary(Boundary::Timer, None).await
    }

    async fn send_client(&mut self, message: SocketMessage) -> bool {
        self.out.send(message).await.is_ok()
    }

    async fn send_upstream(&mut self, message: SocketMessage) -> bool {
        match self.live.sink.as_mut() {
            Some(sink) => sink.send(message).await.is_ok(),
            None => false,
        }
    }

    fn check_text(text: &str) -> Result<(), &'static str> {
        unique_keys(text.as_bytes()).map_err(|_| "invalid_frame")?;
        if gateway_ids(text.as_bytes()).is_empty() {
            Ok(())
        } else {
            Err("managed_resource_id")
        }
    }

    async fn on_client(&mut self, message: SocketMessage) -> Option<SocketEnd> {
        self.live.last_activity = Instant::now();
        if let SocketMessage::Text(text) = &message
            && let Err(reason) = Driver::check_text(text)
        {
            return Some(self.reject(reason).await);
        }
        self.live.window.activity = true;
        if self.send_upstream(message).await {
            None
        } else {
            Some(self.finish(Close::UpstreamEnded).await)
        }
    }

    async fn on_upstream(&mut self, message: SocketMessage) -> Option<SocketEnd> {
        self.live.last_activity = Instant::now();
        self.live.window.activity = true;
        let size = u64::try_from(message.len()).unwrap_or(u64::MAX);
        self.live.window.forwarded_out = self.live.window.forwarded_out.saturating_add(size);
        let mut turn = None;
        if let SocketMessage::Text(text) = &message {
            let seen = self.live.meter.observe(text);
            if seen.started {
                self.live.window.in_flight = true;
            }
            turn = seen.turn;
        }
        match turn {
            Some(result) => {
                self.live.window.in_flight = false;
                self.boundary(Boundary::Turn(Box::new(result)), Some(message))
                    .await
            }
            None => {
                if self.send_client(message).await {
                    None
                } else {
                    Some(self.finish(Close::ClientGone).await)
                }
            }
        }
    }

    async fn reject(&mut self, reason: &'static str) -> SocketEnd {
        tracing::warn!(event = "passthrough_socket_frame_rejected", reason, request_id = %self.live.request_id);
        self.audit_rejection(reason).await;
        let frame = error_frame(reason, "the frame was refused");
        if !self.send_client(frame).await {
            tracing::debug!(event = "passthrough_socket_client_gone_at_rejection");
        }
        self.finish(Close::Rejected).await
    }

    async fn audit_rejection(&mut self, reason: &'static str) {
        let (actor_kind, actor_id, org) = match &self.live.caller {
            SocketCaller::Keyed(principal) => (
                AuditActorKind::Key,
                principal
                    .key
                    .map_or_else(|| "unknown".to_owned(), |key| key.to_string()),
                Some(principal.org),
            ),
            SocketCaller::Anonymous(ip) => (AuditActorKind::System, ip.to_string(), None),
        };
        let entry = AuditEntry {
            id: EventId::new(self.shared.service.p.ids.ulid()),
            actor_kind,
            actor_id,
            action: "ws_frame_rejected",
            target_kind: "passthrough_session",
            target_id: self.live.request_id.to_string(),
            org,
            details: json!({
                "endpoint": self.live.target.id.to_string(),
                "reason": reason,
                "window": self.live.billing.as_ref().map_or(0, |b| b.part),
                "amount": "0",
            }),
        };
        if let Err(failure) = self.shared.audit.record(entry).await {
            tracing::error!(event = "passthrough_socket_audit_failed", %failure);
        }
    }

    fn rater(&self, ledger: &Ledger) -> Rater {
        let target = &self.live.target;
        Rater::new(
            self.shared.service.p.snapshot.clone(),
            ledger.version,
            &ledger.op,
            &target.usage,
            target.cost.bound(),
            target.cost.max_per_request,
            target.cloud.as_deref().map(|cloud| cloud.model.as_str()),
        )
    }

    /// How the open window ends and what it is charged (§8.18.5.4 for the Session form): a
    /// parsed turn or window is charged by what the upstream said, zero is proven only when
    /// nothing flowed and the gateway closed the upstream, everything else unproven is charged
    /// at the declared bound.
    fn judge(&mut self, ledger: &Ledger, boundary: Boundary) -> (End, Charge) {
        let rater = self.rater(ledger);
        let target = Arc::clone(&self.live.target);
        let part = ledger.op.key.part_index;
        let flat = Charge::Flat(Money::new(target.cost.per_request));
        match boundary {
            Boundary::Turn(result) => (End::Completed, rater.charge(*result)),
            Boundary::Timer => {
                let charge = match self.live.meter.protocol {
                    Protocol::Listen => rater.charge(self.live.meter.take_seconds()),
                    Protocol::Opaque if !target.usage.declared() => flat,
                    Protocol::Opaque => {
                        rater.charge(ParseResult::Unparseable(Unparsed::UnknownShape))
                    }
                    Protocol::Realtime | Protocol::Messages => {
                        rater.charge(ParseResult::Unparseable(Unparsed::UsageAbsent))
                    }
                };
                (End::Completed, charge)
            }
            Boundary::Close { close, closed_here } => {
                let window = &self.live.window;
                if window.in_flight {
                    let reason = match close {
                        Close::UpstreamEnded => PartialReason::StreamInterrupted,
                        _ => PartialReason::ClientCancelled,
                    };
                    let evidence = json!({
                        "usage_parse": "cut",
                        "partial_usage": self.live.meter.partial(),
                        "window": part,
                        "ending": close.name(),
                    });
                    (
                        End::Cut(reason, window.forwarded_out),
                        rater.declared(evidence),
                    )
                } else if self.live.meter.protocol == Protocol::Listen
                    && self.live.meter.metadata_seen
                {
                    (End::Completed, rater.charge(self.live.meter.take_seconds()))
                } else if !window.activity && closed_here {
                    (End::NotInvoked, flat)
                } else {
                    let evidence = json!({
                        "usage_parse": "window_unproven",
                        "window": part,
                        "ending": close.name(),
                    });
                    (End::Unknown, rater.declared(evidence))
                }
            }
        }
    }

    async fn forward_then_check(&mut self, raw: Option<SocketMessage>) -> Option<SocketEnd> {
        if let Some(frame) = raw
            && !self.send_client(frame).await
        {
            return Some(self.finish(Close::ClientGone).await);
        }
        match check(&self.limits(), &self.progress()) {
            Some(hit) => Some(self.finish(Close::Limit(hit)).await),
            None => None,
        }
    }

    /// Settles the open window and arms the next in one transaction, then lets the client read
    /// the event that ended the window. When the next window cannot be admitted the upstream is
    /// closed before the client is told.
    async fn boundary(
        &mut self,
        boundary: Boundary,
        raw: Option<SocketMessage>,
    ) -> Option<SocketEnd> {
        let Some(mut billing) = self.live.billing.take() else {
            self.live.settled = self.live.settled.saturating_add(1);
            self.live.window = WindowState::opened_now();
            return self.forward_then_check(raw).await;
        };
        let Some(ledger) = billing.ledger.take() else {
            self.live.billing = Some(billing);
            return Some(self.finish(Close::UpstreamEnded).await);
        };
        let (end, charge) = self.judge(&ledger, boundary);
        let item = ledger.item(end, charge);
        let Ledger { ticket: prev, .. } = ledger;
        let part = billing.part.saturating_add(1);
        let service = Arc::clone(&self.shared.service);
        let next = service.plan(
            &self.live.target,
            window_key(self.live.request_id, part),
            billing.version,
            service.p.clock.now(),
            Vec::new(),
            None,
        );
        let armed = billing
            .admission
            .settle_and_arm(
                &billing.principal,
                prev,
                vec![item.clone()],
                WINDOW_SHAPE,
                next,
                0,
            )
            .await;
        match armed {
            Ok(ticket) => {
                let request_id = self.live.request_id;
                match ledger_of(&billing, &self.live.target, request_id, ticket, part).await {
                    Ok(ledger) => {
                        billing.ledger = Some(ledger);
                        billing.part = part;
                        self.live.billing = Some(billing);
                        self.live.settled = self.live.settled.saturating_add(1);
                        self.live.window = WindowState::opened_now();
                        self.forward_then_check(raw).await
                    }
                    Err(error) => {
                        tracing::error!(event = "passthrough_socket_window_lost", %error);
                        self.live.billing = Some(billing);
                        Some(self.finish(Close::UpstreamEnded).await)
                    }
                }
            }
            Err(not_armed) => Some(self.refused(*not_armed, item, billing, raw).await),
        }
    }

    /// The boundary that did not commit: the upstream is closed first, so it cannot start a
    /// window nobody holds an intent for, then the ended window settles on its own, the client
    /// reads its last event and the error, and the session ends.
    async fn refused(
        &mut self,
        not_armed: NotArmed,
        item: litellm_ports::billing::SettleItem,
        mut billing: Billing,
        raw: Option<SocketMessage>,
    ) -> SocketEnd {
        let NotArmed { prev, failure } = not_armed;
        tracing::warn!(
            event = "passthrough_socket_next_window_refused",
            code = failure.code()
        );
        self.close_upstream().await;
        if let Err(error) =
            settle_with_retries(&*billing.admission, billing.retries, prev, vec![item], 0).await
        {
            tracing::error!(event = "passthrough_socket_settlement_failed", %error);
        }
        if let Some(frame) = raw
            && !self.send_client(frame).await
        {
            tracing::debug!(event = "passthrough_socket_client_gone_at_refusal");
        }
        let message = AppError::Admission(failure.clone()).client_message();
        let code = match failure {
            crate::admission::AdmissionFailure::BudgetExceeded { .. } => "insufficient_quota",
            crate::admission::AdmissionFailure::RateLimited(_) => "rate_limit_exceeded",
            _ => "server_error",
        };
        if !self.send_client(error_frame(code, &message)).await {
            tracing::debug!(event = "passthrough_socket_client_gone_at_refusal");
        }
        release_session(&*billing.admission, billing.retries, billing.session.take()).await;
        SocketEnd::NextWindowRefused
    }

    async fn close_upstream(&mut self) -> bool {
        let Some(mut sink) = self.live.sink.take() else {
            return false;
        };
        match tokio::time::timeout(
            self.shared.cfg.close_grace,
            SinkExt::<SocketMessage>::close(&mut sink),
        )
        .await
        {
            Ok(Ok(())) => {}
            Ok(Err(_)) | Err(_) => {
                tracing::debug!(event = "passthrough_socket_close_unclean");
            }
        }
        true
    }

    /// The one exit of a session that is not refused at a boundary: the client hears why, the
    /// upstream is closed, the open window settles and the permit is released.
    async fn finish(&mut self, close: Close) -> SocketEnd {
        match close {
            Close::Limit(hit) => {
                let frame = error_frame(SESSION_LIMIT_CODE, hit.message());
                self.send_client(frame).await;
            }
            Close::Shutdown => {
                let frame = error_frame("gateway_shutdown", "the gateway is shutting down");
                self.send_client(frame).await;
            }
            Close::ClientGone | Close::UpstreamEnded | Close::Rejected => {}
        }
        let closed_here = self.close_upstream().await && !matches!(close, Close::UpstreamEnded);
        if let Some(mut billing) = self.live.billing.take() {
            if let Some(ledger) = billing.ledger.take() {
                let (end, charge) = self.judge(&ledger, Boundary::Close { close, closed_here });
                ledger.settle(end, charge).await;
            }
            release_session(&*billing.admission, billing.retries, billing.session.take()).await;
        }
        tracing::info!(event = "passthrough_socket_closed", ending = close.name(), request_id = %self.live.request_id);
        match close {
            Close::ClientGone => SocketEnd::ClientClosed,
            Close::UpstreamEnded => SocketEnd::UpstreamEnded,
            Close::Limit(hit) => SocketEnd::Limit(hit),
            Close::Shutdown => SocketEnd::Shutdown,
            Close::Rejected => SocketEnd::FrameRejected,
        }
    }
}
