//! The Session shape (design §8.18.1, §8.18.5): a long-lived bidirectional connection whose
//! billing runs per turn window. [`SessionPipeline`] holds the session's concurrency permit,
//! arms a billable window before the upstream can bill anything, and settles each window in the
//! one transaction that arms the next. The wire shapes of one provider family are a
//! [`SessionEndpoint`].

mod engine;
mod helpers;
mod realtime;
mod ws_responses;

use std::collections::BTreeSet;

use bytes::Bytes;
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::ids::RequestId;
use litellm_domain::session::limits::LimitHit;
use litellm_domain::session::turn_bound::{TurnCtx, bound};
use litellm_domain::usage::detail::EndpointFamily;
use litellm_domain::usage::{ServiceUnit, Usage, UsageSource};
use litellm_ports::config::DeploymentRow;
use litellm_ports::session::UpstreamEvent;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::auth::{Credentials, RequestContext};

pub use engine::{SESSION_LIMIT_CODE, SessionConfig, SessionPipeline};
pub use helpers::{
    HelperConfig, HelperInbound, HelperOutcome, MAX_HELPER_BODY_BYTES, RealtimeHelpers,
};
pub use litellm_ports::audit::AuditSink;
pub use litellm_ports::session::RealtimeHelper;
pub(crate) use realtime::realtime_usage;
pub use realtime::{
    AllowAll, GeminiLiveEndpoint, LiveWire, RealtimeEndpoint, TranscriptionCheck, TranscriptionCx,
    live_wire,
};
pub use ws_responses::{WsResponsesConfig, WsResponsesEndpoint};

/// What the edge hands the session engine after the upgrade request.
pub struct SessionInbound {
    pub creds: Option<Credentials>,
    pub ctx: RequestContext,
    /// The query parameters of the upgrade request (`model`, `intent`, ...).
    pub query: Vec<(String, String)>,
    pub request_id: RequestId,
    /// Cancelled when the gateway shuts down.
    pub cancel: CancellationToken,
}

/// The client side of the connection as two channels the edge pumps: text frames from the
/// client, and text frames to it. The client is gone when `incoming` ends or `outgoing` refuses.
pub struct ClientSocket {
    pub incoming: mpsc::Receiver<Bytes>,
    pub outgoing: mpsc::Sender<Bytes>,
}

/// How a session ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionEnd {
    ClientClosed,
    UpstreamEnded,
    Limit(LimitHit),
    /// The next turn could not be admitted (budget or token limits).
    NextTurnRefused,
    Shutdown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionSummary {
    pub turns: u32,
    pub end: SessionEnd,
}

/// What the gateway enforces on one upstream session (§8.18.5.2, §8.18.5.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionOverrides {
    /// The cap on a response's output tokens: the deployment's `max_response_output_tokens`.
    pub max_response_output_tokens: Option<u64>,
    /// The upstream can be told not to start responses by itself, so the gateway starts them.
    pub can_disable_auto_reply: bool,
    /// Every transcription completion ends a window and the window is billed by the second:
    /// `intent=transcription`, or a provider whose realtime sessions only transcribe, whatever the
    /// client asks.
    pub transcription_only: bool,
    /// The input transcription models a client may name: the deployment's
    /// `realtime_transcription_models` (ruling 132). Any other is refused.
    pub transcription_models: BTreeSet<String>,
}

/// What the gateway makes of a frame from the client.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClientFrameKind {
    SessionUpdate,
    AudioAppend {
        bytes: u64,
    },
    AudioCommit,
    ResponseCreate,
    UserTextMessage,
    Other,
    /// Not a well-formed event: it is never forwarded.
    Invalid,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnEnd {
    pub usage: Option<Usage>,
    pub cancelled: bool,
}

/// What the gateway makes of an event from the upstream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpstreamEventKind {
    TurnStarted,
    TurnDone(TurnEnd),
    /// A transcription event that is not a completion: the window is billed.
    TranscriptionActivity,
    TranscriptionDone {
        usage: Option<Usage>,
        transcript: Option<String>,
    },
    /// Usage the upstream reports apart from the end of a turn.
    UsageObserved(Usage),
    /// The upstream took the input audio buffer, so a turn it does not start itself can begin.
    AudioCommitted,
    OutputAudio {
        bytes: u64,
    },
    Error(String),
    Other,
}

/// What a window observed, for its usage.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TurnObservation {
    pub usage: Option<Usage>,
    pub transcription: Option<Usage>,
    pub audio_in_seconds: u64,
    /// The forwarded input audio as audio tokens, at the rate the window's bound reserved.
    pub audio_in_tokens: u64,
    /// The window bills its input audio by the second (transcription-only, or a gateway-metered
    /// table); otherwise by the audio token, the meter its bound priced.
    pub bills_audio_seconds: bool,
    pub text_messages: u64,
    /// The price table has a per-text-message price, which then bills the client's messages.
    pub bills_text_messages: bool,
    /// The price table bills seconds and messages and no tokens, so the gateway's own counts
    /// are the authority and the upstream reports no usage.
    pub gateway_metered: bool,
}

/// The usage of a window and whether the upstream stood behind it.
#[derive(Debug, Clone, PartialEq)]
pub struct MeterResult {
    pub usage: Usage,
    pub reported: bool,
}

/// The wire shapes of one session family.
pub trait SessionEndpoint: Send + Sync + 'static {
    const FAMILY: EndpointFamily;

    /// The wire reads the transcription events that end and bill a transcription-only window. A
    /// session the provider declares transcription-only is refused on any other wire, where its
    /// windows would settle without them.
    const SERVES_TRANSCRIPTION: bool = false;

    /// The model the client asked for.
    fn model(query: &[(String, String)]) -> Option<&str>;

    fn session_overrides(d: &DeploymentRow, query: &[(String, String)]) -> SessionOverrides;

    /// The first frame the gateway sends upstream, which enforces the output cap and the
    /// manual start of responses.
    fn session_setup(o: &SessionOverrides) -> Option<Bytes>;

    fn classify_client(frame: &[u8]) -> ClientFrameKind;

    /// The client's frame as it goes upstream: a `session.update` has the output cap and the
    /// manual start of responses put back.
    fn rewrite_client(frame: Bytes, kind: ClientFrameKind, o: &SessionOverrides) -> Bytes;

    /// The error event that refuses a client frame the gateway does not forward: an event type or
    /// a field outside the dialect's allowlist (user ruling 2026-12-06, ruling 123), or an output
    /// cap above the deployment's (coordinator ruling 100). The session stays open with its
    /// previous settings and the frame counts toward nothing the window bills. `None` forwards it.
    fn refuse_client(
        _frame: &[u8],
        _kind: ClientFrameKind,
        _o: &SessionOverrides,
    ) -> Option<Bytes> {
        None
    }

    /// The input transcription model a forwarded `session.update` names, which prices the
    /// transcription the window reports from then on (ruling 132). `None` names none.
    fn transcription_model(_frame: &[u8]) -> Option<String> {
        None
    }

    fn classify_upstream(e: &UpstreamEvent) -> Vec<UpstreamEventKind>;

    /// The frame that starts a response upstream.
    fn create_response() -> Bytes;

    /// The error event the client reads before the session closes.
    fn error_frame(code: &str, message: &str) -> Bytes;

    fn turn_bound(ctx: &TurnCtx<'_>, price: &PriceVersion) -> Result<UpperBound, Unboundable> {
        bound(ctx, price)
    }

    /// The usage a window settles: the upstream's own figures, or, when it reported none, the
    /// input audio that was forwarded, on the meter the window's bound priced.
    fn turn_meter(turn: &TurnObservation) -> MeterResult {
        meter(turn)
    }
}

fn meter(turn: &TurnObservation) -> MeterResult {
    let from_upstream = turn.usage.is_some() || turn.transcription.is_some();
    let mut usage = Usage::default();
    for part in [&turn.usage, &turn.transcription].into_iter().flatten() {
        usage = add(usage, part);
    }
    if !from_upstream {
        usage = Usage::estimated();
        if !turn.bills_audio_seconds {
            usage.audio_in = turn.audio_in_tokens;
        } else if turn.audio_in_seconds > 0 {
            usage.service.insert(
                ServiceUnit::AudioInSeconds,
                litellm_domain::money::Quantity::from_u64(turn.audio_in_seconds),
            );
        }
    }
    if turn.bills_text_messages && turn.text_messages > 0 {
        usage.service.insert(
            ServiceUnit::TextMessages,
            litellm_domain::money::Quantity::from_u64(turn.text_messages),
        );
    }
    MeterResult {
        usage,
        reported: from_upstream || turn.gateway_metered,
    }
}

/// The sum of two usages; the first one's tier and source stand.
fn add(a: Usage, b: &Usage) -> Usage {
    let mut sum = Usage {
        input_uncached: a.input_uncached.saturating_add(b.input_uncached),
        cache_read: a.cache_read.saturating_add(b.cache_read),
        cache_write_5m: a.cache_write_5m.saturating_add(b.cache_write_5m),
        cache_write_1h: a.cache_write_1h.saturating_add(b.cache_write_1h),
        cache_write_12h: a.cache_write_12h.saturating_add(b.cache_write_12h),
        output_text: a.output_text.saturating_add(b.output_text),
        output_reasoning: a.output_reasoning.saturating_add(b.output_reasoning),
        audio_in: a.audio_in.saturating_add(b.audio_in),
        audio_out: a.audio_out.saturating_add(b.audio_out),
        image_in: a.image_in.saturating_add(b.image_in),
        image_out: a.image_out.saturating_add(b.image_out),
        video_in: a.video_in.saturating_add(b.video_in),
        cache_read_audio: a.cache_read_audio.saturating_add(b.cache_read_audio),
        cache_read_image: a.cache_read_image.saturating_add(b.cache_read_image),
        citation: a.citation.saturating_add(b.citation),
        requests: a.requests.saturating_add(b.requests),
        ..a
    };
    for (unit, quantity) in &b.service {
        let total = sum
            .service
            .get(unit)
            .map_or(quantity.value(), |held| held.value() + quantity.value());
        if let Ok(total) = litellm_domain::money::Quantity::new(total) {
            sum.service.insert(unit.clone(), total);
        }
    }
    if b.usage_source == UsageSource::Upstream {
        sum.usage_source = UsageSource::Upstream;
    }
    sum
}
