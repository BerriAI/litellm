//! A call served through a bridge (design §7.5): the adapter of the chosen deployment speaks one
//! of chat, messages and responses but not the endpoint's protocol, so the endpoint's request goes
//! to it as a request of that protocol and the answer, whole or streamed, comes back as the
//! endpoint's own. Only the wire shapes change: the usage the adapter reports is the usage the
//! ledger settles, and the stream keeps the commit point, the cut handling and the usage chunk of
//! the endpoint it serves.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use futures_util::future::BoxFuture;
use futures_util::stream::{self, BoxStream};
use futures_util::{FutureExt, StreamExt};
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::policy::UnsupportedPolicy;
use litellm_domain::usage::Usage;
use litellm_ports::provider::{Call, Outcome, ProviderPorts, StreamItem, UpstreamError};
use litellm_ports::telemetry::Metrics;
use litellm_protocol::{chat, messages, responses};

use super::attempt::{Opened, internal_failure};
use super::{CallEndpoint, ChatEndpoint, Identity};
use crate::bridge::b1::JsonAnswer;
use crate::bridge::b7::{IdRestore, ReplyCx, ResponseError, StreamFault, Streamed};
use crate::bridge::{Bridge, BridgeCx, EffortTable, LossyReport, ModelCaps};

/// The request of a bridged attempt, in the protocol the deployment's adapter speaks.
pub(super) enum BridgedRequest {
    Chat(chat::Request),
    Messages(messages::Request),
    Responses(responses::Request),
}

/// What the adapter answered a [`BridgedRequest`] with.
pub(super) enum BridgedOutcome {
    Chat(Outcome<chat::Response, chat::Chunk>),
    Messages(Outcome<messages::Response, messages::StreamEvent>),
    Responses(Outcome<responses::Response, responses::StreamEvent>),
}

/// The bridged request of an attempt, with what its response direction reads.
pub(super) struct TargetBridge {
    pub(super) bridge: Bridge,
    pub(super) request: BridgedRequest,
    pub(super) ids: IdRestore,
    pub(super) target_model: String,
    pub(super) caps: ModelCaps,
    pub(super) unsupported: UnsupportedPolicy,
    pub(super) catalog_max_output: Option<u64>,
    pub(super) created: u64,
    pub(super) reasoning_requested: bool,
    pub(super) json_answer: JsonAnswer,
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

/// `shell` (a call whose request has been taken out) carrying `request`.
fn carry<'a, T, U>(shell: Call<'a, T>, request: U) -> Call<'a, U> {
    Call {
        request,
        deployment: shell.deployment,
        credentials: shell.credentials,
        timeouts: shell.timeouts,
        request_budget: shell.request_budget,
        cancel: shell.cancel,
        span: shell.span,
        attempt_index: shell.attempt_index,
        session_id: shell.session_id,
        client_headers: shell.client_headers,
    }
}

impl TargetBridge {
    /// Calls the port of the protocol this bridge converted to; `None` when the adapter has none.
    pub(super) fn call<'a>(
        &self,
        ports: &'a ProviderPorts,
        shell: Call<'a, ()>,
    ) -> Option<BoxFuture<'a, Result<BridgedOutcome, UpstreamError>>> {
        Some(match &self.request {
            BridgedRequest::Chat(request) => {
                let port = ports.chat.as_ref()?;
                let call = port.chat(carry(shell, request.clone()));
                async move { Ok(BridgedOutcome::Chat(call.await?)) }.boxed()
            }
            BridgedRequest::Messages(request) => {
                let port = ports.messages.as_ref()?;
                let call = port.messages(carry(shell, request.clone()));
                async move { Ok(BridgedOutcome::Messages(call.await?)) }.boxed()
            }
            BridgedRequest::Responses(request) => {
                let port = ports.responses.as_ref()?;
                let call = port.responses(carry(shell, request.clone()));
                async move { Ok(BridgedOutcome::Responses(call.await?)) }.boxed()
            }
        })
    }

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

    /// The endpoint's answer to the adapter's `outcome`.
    pub(super) fn open<E: CallEndpoint>(
        &self,
        outcome: BridgedOutcome,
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
            json_answer: self.json_answer,
        };
        let conversion = Conversion {
            bridge: self.bridge,
            streaming,
            metrics,
        };
        match outcome {
            BridgedOutcome::Chat(outcome) => conversion.open::<E, _, _>(
                outcome,
                |resp| E::from_chat_response(resp, &reply),
                |stream| E::from_chat_stream(stream, &reply),
            ),
            BridgedOutcome::Messages(outcome) => conversion.open::<E, _, _>(
                outcome,
                |resp| E::from_messages_response(resp, &reply),
                |stream| E::from_messages_stream(stream, &reply),
            ),
            BridgedOutcome::Responses(outcome) => conversion.open::<E, _, _>(
                outcome,
                |resp| E::from_responses_response(resp, &reply),
                |stream| E::from_responses_stream(stream, &reply),
            ),
        }
    }
}

/// The response direction of one bridged attempt, over the protocol of its adapter.
struct Conversion<'a> {
    bridge: Bridge,
    streaming: bool,
    metrics: &'a Arc<dyn Metrics>,
}

type Converted<E> = Option<Result<(<E as CallEndpoint>::Resp, LossyReport), ResponseError>>;
type Events<E> =
    Option<BoxStream<'static, Result<Streamed<<E as CallEndpoint>::Chunk>, StreamFault>>>;

impl Conversion<'_> {
    fn open<E, R, C>(
        &self,
        outcome: Outcome<R, C>,
        response: impl FnOnce(R) -> Converted<E>,
        events: impl FnOnce(BoxStream<'static, Result<C, StreamFault>>) -> Events<E>,
    ) -> Result<Opened<E>, UpstreamError>
    where
        E: CallEndpoint,
        C: ChunkUsage + Send + 'static,
    {
        match outcome {
            Outcome::Complete(resp, usage) if !self.streaming => {
                let (resp, report) = response(resp)
                    .ok_or_else(internal_failure)?
                    .map_err(|error| response_failure(&error))?;
                report.record(self.bridge, &**self.metrics);
                Ok(Opened::Complete(resp, usage))
            }
            Outcome::Stream(upstream) if self.streaming => {
                let usage = Arc::new(Mutex::new(None::<Usage>));
                let failure = Arc::new(Mutex::new(None::<UpstreamError>));
                let chunks = split(upstream, &usage, &failure);
                let events = events(chunks).ok_or_else(internal_failure)?;
                Ok(Opened::Stream(rejoin::<E>(
                    events,
                    usage,
                    failure,
                    self.bridge,
                    Arc::clone(self.metrics),
                )))
            }
            Outcome::Complete(..) | Outcome::Stream(_) => Err(internal_failure()),
        }
    }
}

/// What a bridged stream's chunks say about their usage: the one protocol whose usage figure is a
/// chunk of its own (chat) can be given the closing chunk of an upstream that reported its usage
/// out of band; the others carry usage in their own events and are left as they are.
trait ChunkUsage: Sized {
    fn carries_usage(&self) -> bool;
    fn identity(&self) -> Option<Identity>;
    fn usage_chunk(identity: Option<&Identity>, usage: &Usage) -> Option<Self>;
}

impl ChunkUsage for chat::Chunk {
    fn carries_usage(&self) -> bool {
        ChatEndpoint::carries_usage(self)
    }

    fn identity(&self) -> Option<Identity> {
        ChatEndpoint::identity(self)
    }

    fn usage_chunk(identity: Option<&Identity>, usage: &Usage) -> Option<Self> {
        ChatEndpoint::usage_chunk(identity, usage)
    }
}

impl ChunkUsage for messages::StreamEvent {
    fn carries_usage(&self) -> bool {
        false
    }

    fn identity(&self) -> Option<Identity> {
        None
    }

    fn usage_chunk(_: Option<&Identity>, _: &Usage) -> Option<Self> {
        None
    }
}

impl ChunkUsage for responses::StreamEvent {
    fn carries_usage(&self) -> bool {
        false
    }

    fn identity(&self) -> Option<Identity> {
        None
    }

    fn usage_chunk(_: Option<&Identity>, _: &Usage) -> Option<Self> {
        None
    }
}

/// What the chunks seen so far say about the stream.
#[derive(Default)]
struct Seen {
    identity: Option<Identity>,
    usage_chunk: bool,
}

/// The chunks of the upstream stream. Its usage and its failure are kept aside, which the
/// bridge reads as plain chunks and faults. A chat upstream that reported its usage out of band is
/// given the closing usage chunk of an OpenAI-shaped one, so that the client's own usage figures
/// are the ledger's on a bridged stream as on a chat one.
fn split<C: ChunkUsage + Send + 'static>(
    upstream: BoxStream<'static, Result<StreamItem<C>, UpstreamError>>,
    usage: &Arc<Mutex<Option<Usage>>>,
    failure: &Arc<Mutex<Option<UpstreamError>>>,
) -> BoxStream<'static, Result<C, StreamFault>> {
    let seen = Arc::new(Mutex::new(Seen::default()));
    let (kept, noted) = (Arc::clone(usage), Arc::clone(&seen));
    let failed = Arc::clone(failure);
    let events = upstream.filter_map(move |item| {
        std::future::ready(match item {
            Ok(StreamItem::Event(chunk)) => {
                let mut seen = locked(&noted);
                seen.usage_chunk |= chunk.carries_usage();
                if seen.identity.is_none() {
                    seen.identity = chunk.identity();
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
        C::usage_chunk(seen.identity.as_ref(), &reported).map(Ok)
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
