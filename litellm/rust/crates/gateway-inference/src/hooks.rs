//! The proxy's callback hooks around one call, at the points `ProxyBaseLLMRequestProcessing`
//! runs them. The [`Host`](crate::Host) the gateway was built with answers them, so a route
//! tells what happened to its call and never learns which callbacks hear it.

use std::{
    future::Future,
    sync::{Arc, OnceLock},
    time::SystemTime,
};

use axum::{http::StatusCode, response::Response};
use futures_util::{StreamExt, stream};
use litellm_framer::sse::SseBlock;
use litellm_gateway_auth::Authenticated;
use litellm_llms_types::formats::chat_completions::ChatCompletionsUsage;
use litellm_router_core::{Deployment, RouterResponse};
use serde_json::{Map, Value};
use tokio::sync::oneshot;

use crate::{
    Ended, Gateway, Host,
    headers::Routing,
    record::{self, AttemptRecord, CallFailure, ServedDeployment},
    routing::RouteChunks,
    serve::Endpoint,
    stream_event::{Counts, Read},
    stream_outcome::{self, Outcome, StreamFailure},
};

/// The route a call came in on, each named as Python's `call_type` for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub enum CallType {
    AnthropicMessages,
    Aocr,
}

/// A call a callback refused, as the proxy's `ProxyException` carries it to a route's handler.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Refusal {
    pub status: StatusCode,
    pub message: String,
    /// The exception's `type`, when it is not the one its status gives.
    pub kind: Option<String>,
    /// The exception's `code`, when it is not its status.
    pub code: Option<String>,
    /// In the order Python sends them.
    pub headers: Vec<(String, String)>,
    /// Python raises it while it authenticates the request, before the route's handler runs, so
    /// its exception handler renders it.
    pub at_authentication: bool,
}

impl Refusal {
    pub fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
            ..Self::default()
        }
    }
}

/// How a hook ended a call: a callback refused it, or one failed on a hook where the proxy raises
/// what its hook raises. The failure keeps its cause, which `error.rs` renders.
#[derive(Debug, thiserror::Error)]
pub enum HookError {
    #[error("{}", .0.message)]
    Refused(Refusal),
    #[error(transparent)]
    Failed(litellm_error::Source),
}

/// A call that was served, as the success log is told it.
#[derive(Clone, Debug, PartialEq)]
pub struct ServedCall {
    /// The model group that served it, an alias resolved, as the proxy logs it.
    pub model_group: String,
    /// The deployment that answered.
    pub deployment: Arc<Deployment>,
    /// The provider's id for the answer, as the response or a stream's first event names it.
    pub response_id: Option<String>,
    /// As Python's litellm `Usage` counts it, `None` for an answer that carries no usage.
    pub usage: Option<ChatCompletionsUsage>,
    /// When a stream's first event arrived, `None` for a complete answer, which Python logs as
    /// starting its completion when it ended.
    pub first_event: Option<SystemTime>,
}

/// The hooks of one call, told in the order the proxy runs them:
///
/// - [`pre_call`](Self::pre_call) before the call is routed (`pre_call_hook`)
/// - [`post_call_success`](Self::post_call_success) on a complete answer only, as
///   `post_call_success_hook` never sees a stream
/// - [`response_headers`](Self::response_headers) on every served answer
///   (`post_call_response_headers_hook`)
/// - [`succeeded`](Self::succeeded) once the call is done: a complete answer after it goes out, a
///   stream when it ends (the success log)
/// - [`failed`](Self::failed) for a call that ends on an error, a refusal by a hook included
///   (`post_call_failure_hook`, then the failure log)
///
/// A stream the client drops before its end tells `succeeded` with what was read of it, once any
/// of it was read, as Python logs the chunks its stream wrapper read when its client disconnects.
/// One dropped before anything of it was read tells neither, so a callback that holds something
/// for the call gives it back when its state for the request is dropped.
/// Accepted difference: an attempt a retry or a fallback answered for is not logged as a
/// failure, since the route only hears how its call ended.
pub trait CallHooks: Send + Sync + 'static {
    /// Every callback sees the call's `body` in turn and may change it or refuse the call. The
    /// body comes back as the callbacks left it.
    fn pre_call(
        &self,
        body: Map<String, Value>,
    ) -> impl Future<Output = Result<Map<String, Value>, HookError>> + Send;

    fn post_call_success(&self) -> impl Future<Output = Result<(), HookError>> + Send;

    /// The callbacks add headers to the response, which they write to the call's record.
    fn response_headers(&self) -> impl Future<Output = ()> + Send;

    fn succeeded(&self, served: ServedCall) -> impl Future<Output = ()> + Send;

    fn failed(&self) -> impl Future<Output = ()> + Send;
}

/// A served call's response with the success log to send once it goes out, `None` for a
/// stream, which sends its own when it ends.
pub(crate) struct HookResponse {
    response: Response,
    success_log: Option<ServedCall>,
}

/// What the post-call hooks leave for a served call's response: the success log of a complete
/// response. The headers they add are in the call's record, which
/// `headers::render_response_headers` writes into the response's head.
pub(crate) struct PostCall {
    success_log: Option<ServedCall>,
}

impl PostCall {
    pub(crate) fn answer(self, response: Response) -> HookResponse {
        HookResponse {
            response,
            success_log: self.success_log,
        }
    }
}

/// Serves one call with the host's hooks around it: `serve` runs on the
/// body the pre-call hook left, a complete answer is logged off the request, as the proxy logs
/// it after it went out, and a call that ends on an error, a refusal by that hook included,
/// tells the hooks it failed once `record_failure` has written how.
pub(crate) async fn around<H, F, Fut, R>(
    gateway: &Gateway<H>,
    identity: &Authenticated<H::Rows>,
    body: Map<String, Value>,
    serve: F,
    record_failure: R,
) -> Result<Response, Ended>
where
    H: Host,
    F: FnOnce(Arc<H::Hooks>, Map<String, Value>) -> Fut,
    Fut: Future<Output = Result<HookResponse, Ended>>,
    R: FnOnce(&mut Ended),
{
    let hooks = Arc::new(gateway.host.hooks(identity));
    let served = match hooks.pre_call(body).await {
        Ok(body) => serve(hooks.clone(), body).await,
        Err(ended) => Err(ended.into()),
    };
    match served {
        Ok(HookResponse {
            response,
            success_log,
        }) => {
            if let Some(served) = success_log {
                litellm_call_scope::spawn_in_call(async move { hooks.succeeded(served).await });
            }
            Ok(response)
        }
        Err(mut ended) => {
            record_failure(&mut ended);
            hooks.failed().await;
            Err(ended)
        }
    }
}

/// What served a call: the model group, an alias resolved, and the deployment that answered.
pub(crate) struct ServedBy {
    pub(crate) model_group: String,
    pub(crate) deployment: Arc<Deployment>,
}

/// What a stream's events told of its answer before it ended: when the first one arrived and the
/// id the provider gave the answer.
#[derive(Default)]
struct StreamSeen {
    first_event: OnceLock<SystemTime>,
    response_id: OnceLock<String>,
}

impl StreamSeen {
    fn see(&self, block: &SseBlock, response_id: fn(&str) -> Option<String>) {
        let Some(event) = block.event.as_ref() else {
            return;
        };
        let _ = self.first_event.get_or_init(SystemTime::now);
        if self.response_id.get().is_none()
            && let Some(id) = response_id(&event.data)
        {
            let _ = self.response_id.set(id);
        }
    }
}

/// A stream `routing::call` holds while another attempt may still answer in its place, with what
/// the hold read of it so far. The call's record keeps it until `post_call` watches the stream, so
/// a call dropped before then is charged as served with it (`serve::ChargedIfDropped`), as
/// Python's stream wrapper logs the chunks it held when its client disconnects.
pub(crate) struct HeldStream {
    routing: Routing,
    model_group: String,
    attempt: AttemptRecord,
    /// What the blocks read so far counted, `None` before the first arrived.
    counted: Option<Counts>,
    seen: StreamSeen,
    /// Closes once the stream is dropped, by which time a meter inside it has settled.
    dropped: oneshot::Receiver<()>,
}

impl HeldStream {
    /// What is kept of the stream of the attempt that served `routed` while it is held, and what
    /// the stream carries until it is dropped (`kept_alive`).
    pub(crate) fn of<R>(
        routed: &RouterResponse<(R, AttemptRecord)>,
    ) -> (oneshot::Sender<()>, Self) {
        let (alive, dropped) = oneshot::channel::<()>();
        let held = Self {
            routing: Routing::served(routed),
            model_group: routed.model_group.clone(),
            attempt: routed.output.response.1.clone(),
            counted: None,
            seen: StreamSeen::default(),
            dropped,
        };
        (alive, held)
    }

    /// `chunks` carrying `alive` until they are dropped.
    pub(crate) fn kept_alive(chunks: RouteChunks, alive: oneshot::Sender<()>) -> RouteChunks {
        chunks
            .map(move |block| {
                let _alive = &alive;
                block
            })
            .boxed()
    }

    pub(crate) fn see(
        &mut self,
        block: &SseBlock,
        read: Read,
        response_id: fn(&str) -> Option<String>,
    ) {
        let counted = self.counted.unwrap_or_default();
        let usage = block
            .event
            .as_ref()
            .and_then(|event| read(&event.data).usage);
        self.counted = Some(usage.map_or(counted, |usage| usage.over(counted)));
        self.seen.see(block, response_id);
    }

    /// Whether any of the stream was read, so a call dropped with it is charged.
    pub(crate) fn read(&self) -> bool {
        self.counted.is_some()
    }

    pub(crate) fn deployment(&self) -> &Deployment {
        &self.attempt.deployment
    }

    /// Tells `hooks` the call was served with this stream, once the stream is dropped: the
    /// attempt that served it goes into the call's record, by `served_deployment`, and its counts
    /// are what the hold read, the output its meter counted in place of the placeholder.
    pub(crate) async fn charge<K: CallHooks>(
        self,
        hooks: Arc<K>,
        usage: fn(Counts) -> Option<ChatCompletionsUsage>,
        served_deployment: ServedDeployment,
    ) {
        let Self {
            routing,
            model_group,
            attempt,
            counted,
            seen,
            dropped,
            ..
        } = self;
        let _ = dropped.await;
        let counts = counted.unwrap_or_default().recounted(attempt.cost.as_ref());
        let deployment = attempt.deployment.clone();
        record::write(|entries| {
            entries.routed(routing, Some(served_deployment), attempt);
            entries.stream_response = true;
        });
        let served = ServedCall {
            model_group,
            deployment,
            response_id: seen.response_id.into_inner(),
            usage: usage(counts),
            first_event: seen.first_event.into_inner(),
        };
        hooks.succeeded(served).await;
    }
}

/// Runs the post-call hooks on the `outcome` that served a call of route `E`, which `served` says
/// served it. A complete answer tells what it counted, and a stream tells how it went once it
/// ends, through the same `stream_outcome::watched` the router hears it from.
pub(crate) async fn post_call<E: Endpoint, K: CallHooks>(
    hooks: &Arc<K>,
    outcome: &mut E::Output,
    served: ServedBy,
) -> Result<PostCall, Ended> {
    let ServedBy {
        model_group,
        deployment,
    } = served;
    let Some((chunks, read)) = E::held(outcome) else {
        E::keep_output(outcome);
        hooks.post_call_success().await?;
        hooks.response_headers().await;
        return Ok(PostCall {
            success_log: Some(ServedCall {
                model_group,
                deployment,
                response_id: E::response_id(outcome),
                usage: E::counts(outcome).and_then(E::usage),
                first_event: None,
            }),
        });
    };
    hooks.response_headers().await;
    record::write(|entries| entries.held = None);
    let post_call = PostCall { success_log: None };
    let hooks = hooks.clone();
    let usage: fn(Counts) -> Option<ChatCompletionsUsage> = E::usage;
    let response_id: fn(&str) -> Option<String> = E::stream_response_id;
    let seen = Arc::new(StreamSeen::default());
    let seeing = seen.clone();
    let unwatched = std::mem::replace(chunks, stream::empty().boxed())
        .inspect(move |block| {
            if let Ok(block) = block {
                seeing.see(block, response_id);
            }
        })
        .boxed();
    let provider = deployment.provider().to_owned();
    *chunks = stream_outcome::watched(
        unwatched,
        read,
        stream_outcome::broke,
        move |failure: StreamFailure<'_, _>| {
            let failure = match failure {
                StreamFailure::Event { status, answer } => CallFailure::error_event(status, answer),
                StreamFailure::Broke(error) => {
                    let timeout = record::read(|entries| {
                        entries
                            .served_deployment
                            .as_ref()
                            .and_then(|served| served.timeout)
                    })
                    .flatten();
                    CallFailure::stream_broke(error, Some(&provider), timeout)
                }
                StreamFailure::ClientDisconnected => CallFailure::ClientDisconnected,
            };
            record::write(|entries| entries.failure = Some(failure));
        },
        move |outcome: Outcome| {
            let (hooks, model_group, deployment, seen) = (
                hooks.clone(),
                model_group.clone(),
                deployment.clone(),
                seen.clone(),
            );
            async move {
                match outcome {
                    Ok(counts) => {
                        let cost = record::read(|entries| {
                            entries
                                .attempt
                                .as_ref()
                                .and_then(|attempt| attempt.cost.clone())
                        })
                        .flatten();
                        let served = ServedCall {
                            model_group,
                            deployment,
                            response_id: seen.response_id.get().cloned(),
                            usage: usage(counts.recounted(cost.as_ref())),
                            first_event: record::read(|entries| entries.first_event)
                                .flatten()
                                .or_else(|| seen.first_event.get().copied()),
                        };
                        hooks.succeeded(served).await;
                    }
                    Err(_) => hooks.failed().await,
                }
            }
        },
    );
    Ok(post_call)
}
