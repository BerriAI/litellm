//! The realtime provider port and the upstream half of a WebSocket session (design §8.18.1
//! `Session` form, §8.18.5).

use std::num::NonZeroU32;
use std::pin::Pin;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use futures_util::sink::Sink;
use futures_util::stream::BoxStream;
use litellm_domain::router::UpstreamErrorClass;
use litellm_protocol::realtime;
use tokio_util::sync::CancellationToken;

use crate::provider::{DeploymentView, Provider, ResolvedCredentials, UpstreamError};

/// How the client asked for the session and what the gateway forces on the upstream one.
#[derive(Debug, Clone)]
pub struct SessionOpen {
    /// The query parameters of the upgrade request that the upstream also takes (`intent`, ...).
    pub query: Vec<(String, String)>,
    /// The deployment's `max_response_output_tokens`, applied to the upstream session (§8.18.5.3).
    pub max_response_output_tokens: Option<NonZeroU32>,
    /// Cancelled when the gateway closes the session; the connect attempt stops with it.
    pub cancel: CancellationToken,
}

/// One frame from the client, forwarded to the upstream as received.
#[derive(Debug, Clone)]
pub struct ClientFrameBytes(pub Bytes);

/// One item the upstream sent.
#[derive(Debug, Clone)]
pub enum UpstreamEvent {
    Event(Box<realtime::ServerEvent>),
    Binary(Bytes),
}

pub type UpstreamSink = Pin<Box<dyn Sink<ClientFrameBytes, Error = UpstreamError> + Send>>;

pub type UpstreamEvents = BoxStream<'static, Result<UpstreamEvent, UpstreamError>>;

type Closer = Box<dyn FnOnce() -> BoxFuture<'static, ()> + Send>;

/// An open upstream session. The stream ends when the upstream closes; `close` ends it from the
/// gateway side and resolves when the upstream connection is gone.
pub struct UpstreamSession {
    pub sink: UpstreamSink,
    pub events: UpstreamEvents,
    closer: Closer,
}

impl UpstreamSession {
    pub fn new(
        sink: UpstreamSink,
        events: UpstreamEvents,
        closer: impl FnOnce() -> BoxFuture<'static, ()> + Send + 'static,
    ) -> UpstreamSession {
        UpstreamSession {
            sink,
            events,
            closer: Box::new(closer),
        }
    }

    /// Closes the upstream connection, consuming the session.
    pub fn close(self) -> BoxFuture<'static, ()> {
        (self.closer)()
    }
}

/// The HTTP helpers of the realtime API (§8.18.3): none of them is a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RealtimeHelper {
    ClientSecret,
    TranscriptionSession,
    /// The WebRTC SDP exchange.
    Call,
}

/// A helper call as it goes upstream: the body and content type the client sent, and nothing
/// else of the client's request.
#[derive(Debug, Clone)]
pub struct HelperRequest {
    pub helper: RealtimeHelper,
    pub content_type: String,
    pub body: Bytes,
    pub query: Vec<(String, String)>,
}

/// The upstream's answer. Headers other than the content type stay behind, so that no upstream
/// URL or pointer reaches the client.
#[derive(Clone)]
pub struct HelperReply {
    pub status: u16,
    pub content_type: String,
    pub body: Bytes,
}

// Manual: the body of a client secret answer must not reach a log.
impl std::fmt::Debug for HelperReply {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HelperReply")
            .field("status", &self.status)
            .field("content_type", &self.content_type)
            .finish_non_exhaustive()
    }
}

pub trait RealtimeProvider: Provider {
    fn connect<'a>(
        &'a self,
        d: &'a DeploymentView<'a>,
        c: &'a ResolvedCredentials,
        open: SessionOpen,
    ) -> BoxFuture<'a, Result<UpstreamSession, UpstreamError>>;

    /// One of the HTTP helpers. A provider that does not serve them refuses every one.
    fn helper<'a>(
        &'a self,
        _d: &'a DeploymentView<'a>,
        _c: &'a ResolvedCredentials,
        _request: HelperRequest,
    ) -> BoxFuture<'a, Result<HelperReply, UpstreamError>> {
        Box::pin(std::future::ready(Err(UpstreamError {
            class: UpstreamErrorClass::BadRequest,
            status: Some(501),
            provider_code: None,
            retry_after: None,
            sent: false,
        })))
    }
}
