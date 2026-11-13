//! A call served through a bridge (design §7.5): the adapter of the chosen deployment speaks chat
//! only, so the endpoint's request goes to it as a chat request and the chat answer, whole or
//! streamed, comes back as the endpoint's own. Only the wire shapes change: the usage the chat
//! adapter reports is the usage the ledger settles, and the stream keeps the commit point, the
//! cut handling and the usage chunk of the endpoint it serves.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use futures_util::StreamExt;
use futures_util::stream::{self, BoxStream};
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::policy::UnsupportedPolicy;
use litellm_domain::usage::Usage;
use litellm_ports::provider::{Outcome, StreamItem, UpstreamError};
use litellm_ports::telemetry::Metrics;
use litellm_protocol::chat;

use super::attempt::{Opened, internal_failure};
use super::{CallEndpoint, ChatEndpoint, Identity};
use crate::bridge::b7::{IdRestore, ReplyCx, ResponseError, StreamFault, Streamed};
use crate::bridge::{Bridge, BridgeCx, EffortTable, ModelCaps};

/// The chat request of a bridged attempt, with what its response direction reads.
pub(super) struct ChatBridge {
    pub(super) bridge: Bridge,
    pub(super) request: chat::Request,
    pub(super) ids: IdRestore,
    pub(super) target_model: String,
    pub(super) caps: ModelCaps,
    pub(super) unsupported: UnsupportedPolicy,
    pub(super) catalog_max_output: Option<u64>,
    pub(super) created: u64,
    pub(super) reasoning_requested: bool,
}

fn locked<T>(cell: &Mutex<T>) -> MutexGuard<'_, T> {
    cell.lock().unwrap_or_else(PoisonError::into_inner)
}

fn fault_of(error: &UpstreamError) -> StreamFault {
    match error.class {
        UpstreamErrorClass::Overloaded => StreamFault::Overloaded,
        UpstreamErrorClass::RateLimited => StreamFault::RateLimited,
        UpstreamErrorClass::BadRequest
        | UpstreamErrorClass::ContextWindow
        | UpstreamErrorClass::ContentPolicy => StreamFault::InvalidRequest,
        UpstreamErrorClass::Timeout | UpstreamErrorClass::Connection => StreamFault::Truncated,
        UpstreamErrorClass::Auth
        | UpstreamErrorClass::PaymentRequired
        | UpstreamErrorClass::NotFound
        | UpstreamErrorClass::Server => StreamFault::Upstream,
    }
}

fn error_of(fault: StreamFault) -> UpstreamError {
    let class = match fault {
        StreamFault::Overloaded => UpstreamErrorClass::Overloaded,
        StreamFault::RateLimited => UpstreamErrorClass::RateLimited,
        StreamFault::InvalidRequest => UpstreamErrorClass::BadRequest,
        StreamFault::Truncated => UpstreamErrorClass::Connection,
        StreamFault::Upstream | StreamFault::Unsupported | StreamFault::Malformed => {
            UpstreamErrorClass::Server
        }
    };
    UpstreamError {
        class,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: true,
    }
}

fn response_failure(error: &ResponseError) -> UpstreamError {
    match error {
        ResponseError::Upstream(fault) => error_of(*fault),
        ResponseError::Bridge(_) => error_of(StreamFault::Unsupported),
    }
}

impl ChatBridge {
    pub(super) fn cx<'a>(&'a self, effort: &'a EffortTable) -> BridgeCx<'a> {
        BridgeCx {
            target_model: &self.target_model,
            target_model_caps: self.caps,
            same_provider_family: false,
            unsupported: self.unsupported,
            catalog_max_output: self.catalog_max_output,
            effort_table: effort,
        }
    }

    /// The endpoint's answer to the chat adapter's `outcome`.
    pub(super) fn open<E: CallEndpoint>(
        &self,
        outcome: Outcome<chat::Response, chat::Chunk>,
        streaming: bool,
        effort: &EffortTable,
        metrics: &Arc<dyn Metrics>,
    ) -> Result<Opened<E>, UpstreamError> {
        let cx = self.cx(effort);
        let reply = ReplyCx {
            bridge: &cx,
            ids: &self.ids,
            created: self.created,
            reasoning_requested: self.reasoning_requested,
        };
        match outcome {
            Outcome::Complete(resp, usage) if !streaming => {
                let (resp, report) = E::from_chat_response(resp, &reply)
                    .ok_or_else(internal_failure)?
                    .map_err(|error| response_failure(&error))?;
                report.record(self.bridge, &**metrics);
                Ok(Opened::Complete(resp, usage))
            }
            Outcome::Stream(upstream) if streaming => {
                let usage = Arc::new(Mutex::new(None::<Usage>));
                let failure = Arc::new(Mutex::new(None::<UpstreamError>));
                let chunks = split(upstream, &usage, &failure);
                let events = E::from_chat_stream(chunks, &reply).ok_or_else(internal_failure)?;
                Ok(Opened::Stream(rejoin::<E>(
                    events,
                    usage,
                    failure,
                    self.bridge,
                    Arc::clone(metrics),
                )))
            }
            Outcome::Complete(..) | Outcome::Stream(_) => Err(internal_failure()),
        }
    }
}

/// What the chat chunks seen so far say about the stream.
#[derive(Default)]
struct Seen {
    identity: Option<Identity>,
    usage_chunk: bool,
}

/// The chat chunks of the upstream stream. Its usage and its failure are kept aside, which the
/// bridge reads as plain chunks and faults. An upstream that reported its usage out of band is
/// given the closing usage chunk of an OpenAI-shaped one, so that the client's own usage figures
/// are the ledger's on a bridged stream as on a chat one.
fn split(
    upstream: BoxStream<'static, Result<StreamItem<chat::Chunk>, UpstreamError>>,
    usage: &Arc<Mutex<Option<Usage>>>,
    failure: &Arc<Mutex<Option<UpstreamError>>>,
) -> BoxStream<'static, Result<chat::Chunk, StreamFault>> {
    let seen = Arc::new(Mutex::new(Seen::default()));
    let (kept, noted) = (Arc::clone(usage), Arc::clone(&seen));
    let failed = Arc::clone(failure);
    let events = upstream.filter_map(move |item| {
        std::future::ready(match item {
            Ok(StreamItem::Event(chunk)) => {
                let mut seen = locked(&noted);
                seen.usage_chunk |= ChatEndpoint::carries_usage(&chunk);
                if seen.identity.is_none() {
                    seen.identity = ChatEndpoint::identity(&chunk);
                }
                Some(Ok(chunk))
            }
            Ok(StreamItem::Usage(reported)) => {
                *locked(&kept) = Some(reported);
                None
            }
            Err(error) => {
                let fault = fault_of(&error);
                *locked(&failed) = Some(error);
                Some(Err(fault))
            }
        })
    });
    let usage = Arc::clone(usage);
    let failure = Arc::clone(failure);
    let closing = stream::once(async move {
        let seen = locked(&seen);
        if seen.usage_chunk || locked(&failure).is_some() {
            return None;
        }
        let reported = locked(&usage).clone()?;
        ChatEndpoint::usage_chunk(seen.identity.as_ref(), &reported).map(Ok)
    })
    .filter_map(std::future::ready);
    events.chain(closing).boxed()
}

/// The endpoint's events, then the usage the chat adapter reported, as the stream the pipeline
/// reads. A fault the upstream raised keeps its own error; one the bridge raised becomes one.
fn rejoin<E: CallEndpoint>(
    events: BoxStream<'static, Result<Streamed<E::Chunk>, StreamFault>>,
    usage: Arc<Mutex<Option<Usage>>>,
    failure: Arc<Mutex<Option<UpstreamError>>>,
    bridge: Bridge,
    metrics: Arc<dyn Metrics>,
) -> BoxStream<'static, Result<StreamItem<E::Chunk>, UpstreamError>>
where
    E::Chunk: 'static,
{
    let body = events.filter_map(move |item| {
        std::future::ready(match item {
            Ok(Streamed::Event(event)) => Some(Ok(StreamItem::Event(event))),
            Ok(Streamed::Lossy(report)) => {
                report.record(bridge, &*metrics);
                None
            }
            Err(fault) => Some(Err(locked(&failure)
                .take()
                .unwrap_or_else(|| error_of(fault)))),
        })
    });
    let tail = stream::once(async move { locked(&usage).take().map(StreamItem::Usage) })
        .filter_map(|item| std::future::ready(item.map(Ok)));
    body.chain(tail).boxed()
}
