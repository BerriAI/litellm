//! The proxy's callback hooks around one call, at the points `ProxyBaseLLMRequestProcessing`
//! runs them. The [`Host`](crate::Host) the gateway was built with answers them, so a route
//! tells what happened to its call and never learns which callbacks hear it.

use std::{
    future::Future,
    sync::{Arc, OnceLock},
    time::SystemTime,
};

use axum::{http::StatusCode, response::Response};
use futures_util::StreamExt;
use litellm_framer::sse::SseBlock;
use litellm_gateway_auth::Authenticated;
use litellm_gateway_auth_core::AuthzDenial;
use litellm_host::interceptors::Cost;
use litellm_llms_types::formats::chat_completions::ChatCompletionsUsage;
use litellm_router_core::{Deployment, RouterResponse};
use serde_json::{Map, Value};
use tokio::sync::oneshot;

use crate::{
    Ended, Error, Gateway, Host,
    headers::Routing,
    observed_stream::BlockWatcher,
    record::{self, AttemptRecord, CallFailure, ServedDeployment},
    routing::RouteChunks,
    serve::Endpoint,
    stream_event::{Counts, Read},
    stream_hold::Chunks,
    stream_outcome::{self, Outcome, StreamFailure},
};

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

    /// The `ModelAccessDeniedProxyException` the proxy raises while it authenticates a caller
    /// whose own model list refuses the model.
    pub fn model_access(denial: &AuthzDenial) -> Self {
        let AuthzDenial::ModelAccess { list, .. } = denial;
        Self {
            kind: Some(record::denied_type(*list).to_owned()),
            at_authentication: true,
            ..Self::new(StatusCode::NOT_FOUND, denial.to_string())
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

/// What a call is charged: its usage and its cost, both read off one snapshot of what the served
/// attempt's route settled, so a log never pairs the cost of one reading with the usage of
/// another. Every reader of either reads them here.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Charge {
    /// As Python's litellm `Usage` counts it, `None` for an answer that carries no usage.
    pub usage: Option<ChatCompletionsUsage>,
    /// Never a [`Cost::Metered`]: a stream's meter is read once, into the price it settled, and
    /// `None` when it settled none.
    pub cost: Option<Cost>,
}

impl Charge {
    /// The charge of a complete answer that counted `usage`.
    pub(crate) fn complete(usage: Option<ChatCompletionsUsage>, cost: Option<Cost>) -> Self {
        Self {
            usage,
            cost: cost.and_then(into_settled),
        }
    }

    /// The charge of a stream that counted `counts`, its output the tokens its meter priced in
    /// place of the placeholder of a stream that ended before its final usage.
    pub(crate) fn for_stream(
        counts: Counts,
        cost: Option<Cost>,
        usage: fn(Counts) -> Option<ChatCompletionsUsage>,
    ) -> Self {
        let cost = cost.and_then(into_settled);
        Self {
            usage: usage(counts.with_priced_output(cost.as_ref())),
            cost,
        }
    }
}

fn into_settled(cost: Cost) -> Option<Cost> {
    match cost {
        Cost::Metered(meter) => meter
            .settled_cost()
            .map(|priced| Cost::Priced(Box::new(priced.clone()))),
        settled => Some(settled),
    }
}

/// What the served attempt's route settled the call's cost as, as the call's record holds it.
fn served_cost() -> Option<Cost> {
    record::read(|entries| {
        entries
            .attempt
            .as_ref()
            .and_then(|attempt| attempt.cost.clone())
    })
    .flatten()
}

/// How a call ended. Every way out of a call is one of these, and [`end`] is the one place that
/// writes it to the call's record and tells the hooks.
#[derive(Clone, Debug, PartialEq)]
pub enum Ending {
    /// It was answered, a stream to its end.
    Served(ServedCall),
    /// It ended on an error before any of an answer went out.
    Raised(CallFailure),
    /// Its stream broke or carried the provider's error part way.
    StreamBroke { charge: Charge, cause: CallFailure },
    /// The client dropped its stream after some of it was read, which is charged as served, with
    /// all the provider sent when the stream was read on to its end.
    Disconnected(ServedCall),
    /// The client dropped its stream before anything of it was read.
    Abandoned,
    /// A limit refused it before its body was read.
    RefusedBeforeBody(Refusal),
}

/// Ends a call: writes how it ended to the call's record, then tells `hooks`, so every hook reads
/// a record that already says how the call went. A served call and one the client dropped tell
/// `succeeded`, a failed one `failed`, and an abandoned one neither.
pub(crate) async fn end<K: CallHooks>(hooks: &K, ending: Ending) {
    match ending {
        Ending::Served(served) => {
            record::write(|entries| entries.serve(served));
            hooks.log_success().await;
        }
        Ending::Disconnected(served) => {
            record::write(|entries| {
                entries.failure = Some(CallFailure::ClientDisconnected);
                entries.serve(served);
            });
            hooks.log_success().await;
        }
        Ending::Raised(failure) => {
            record::write(|entries| entries.fail(failure, None));
            hooks.log_failure().await;
        }
        Ending::StreamBroke { charge, cause } => {
            record::write(|entries| entries.fail(cause, Some(charge)));
            hooks.log_failure().await;
        }
        Ending::RefusedBeforeBody(refusal) => {
            let failure = CallFailure::from_error(&Error::Refused(refusal), None, None);
            record::write(|entries| entries.fail(failure, None));
            hooks.log_failure().await;
        }
        Ending::Abandoned => {}
    }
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
    pub charge: Charge,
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
/// - [`failed`](Self::failed) for a call that ends on an error, a refusal by a hook or before the
///   body included (`post_call_failure_hook`, then the failure log)
///
/// Only [`end`] tells the last two, after it wrote how the call ended to the call's record, which
/// is where they read it.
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

    fn log_success(&self) -> impl Future<Output = ()> + Send;

    fn log_failure(&self) -> impl Future<Output = ()> + Send;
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
    pub(crate) fn respond(self, response: Response) -> HookResponse {
        HookResponse {
            response,
            success_log: self.success_log,
        }
    }
}

/// Serves one call with the host's hooks around it: `serve` runs on the body the pre-call hook
/// left, a complete answer is logged off the request, as the proxy logs it after it went out, and
/// a call that ends on an error, a body that could not be read and a refusal by that hook
/// included, ends as what `raised` reads the error as.
pub(crate) async fn around<H, F, Fut, R>(
    gateway: &Gateway<H>,
    identity: &Authenticated<H::Rows>,
    body: Result<Map<String, Value>, Error>,
    serve: F,
    raised: R,
) -> Result<Response, Ended>
where
    H: Host,
    F: FnOnce(Arc<H::Hooks>, Map<String, Value>) -> Fut,
    Fut: Future<Output = Result<HookResponse, Ended>>,
    R: FnOnce(&mut Ended) -> CallFailure,
{
    let hooks = Arc::new(gateway.host.hooks(identity));
    let served = match body {
        Ok(body) => match hooks.pre_call(body).await {
            Ok(body) => serve(hooks.clone(), body).await,
            Err(ended) => Err(ended.into()),
        },
        Err(unread) => Err(unread.into()),
    };
    match served {
        Ok(HookResponse {
            response,
            success_log,
        }) => {
            if let Some(served) = success_log {
                litellm_call_scope::spawn_in_call(async move {
                    end(&*hooks, Ending::Served(served)).await;
                });
            }
            Ok(response)
        }
        Err(mut ended) => {
            let failure = raised(&mut ended);
            end(&*hooks, Ending::Raised(failure)).await;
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
            routing: Routing::from_routed(routed),
            model_group: routed.model_group.clone(),
            attempt: routed.output.response.1.clone(),
            counted: None,
            seen: StreamSeen::default(),
            dropped,
        };
        (alive, held)
    }

    /// `chunks` carrying `alive` until they are dropped.
    pub(crate) fn kept_alive<E: Send + 'static>(
        chunks: Chunks<E>,
        alive: oneshot::Sender<()>,
    ) -> Chunks<E> {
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

    /// Ends the call as one the client dropped with this stream, once the stream is dropped: the
    /// attempt that served it goes into the call's record, by `served_deployment`, and it is
    /// charged what the hold read.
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
        let charge = Charge::for_stream(counted.unwrap_or_default(), attempt.cost.clone(), usage);
        let deployment = attempt.deployment.clone();
        record::write(|entries| {
            entries.record_routing(routing, Some(served_deployment), attempt);
            entries.stream_response = true;
        });
        let served = ServedCall {
            model_group,
            deployment,
            response_id: seen.response_id.into_inner(),
            charge,
            first_event: seen.first_event.into_inner(),
        };
        end(&*hooks, Ending::Disconnected(served)).await;
    }
}

/// Runs the post-call hooks on the `outcome` that served a call of route `E`, which `served` says
/// served it. A complete answer tells what it counted now, and a stream is watched by
/// [`watch_stream`], which tells how it went once it ends.
pub(crate) async fn post_call<E: Endpoint, K: CallHooks>(
    hooks: &Arc<K>,
    outcome: &mut E::Output,
    served: ServedBy,
) -> Result<PostCall, Ended> {
    let Some(chunks) = E::stream_chunks(outcome) else {
        let ServedBy {
            model_group,
            deployment,
        } = served;
        E::keep_output(outcome);
        hooks.post_call_success().await?;
        hooks.response_headers().await;
        return Ok(PostCall {
            success_log: Some(ServedCall {
                model_group,
                deployment,
                response_id: E::response_id(outcome),
                charge: Charge::complete(E::counts(outcome).and_then(E::usage), served_cost()),
                first_event: None,
            }),
        });
    };
    hooks.response_headers().await;
    record::write(|entries| entries.held = None);
    watch_stream::<E, K>(chunks, hooks.clone(), served);
    // The stream's success log is written by its stage when it ends, not here.
    Ok(PostCall { success_log: None })
}

/// Adds the stages that run the post-call hooks to the stream `chunks` holds, so the output that
/// holds it is served through them. They tell how the stream went once
/// it ends, as an [`Ending`], through the same `stream_outcome::stream_reporter` stage the router
/// hears it from.
fn watch_stream<E: Endpoint, K: CallHooks>(
    chunks: &mut RouteChunks,
    hooks: Arc<K>,
    served: ServedBy,
) {
    let ServedBy {
        model_group,
        deployment,
    } = served;
    let usage: fn(Counts) -> Option<ChatCompletionsUsage> = E::usage;
    let response_id: fn(&str) -> Option<String> = E::stream_response_id;
    let seen = Arc::new(StreamSeen::default());
    let seeing = seen.clone();
    let provider = deployment.provider().to_owned();
    let reporter = stream_outcome::stream_reporter(
        stream_outcome::broke,
        move |failure: StreamFailure<'_, _>| match failure {
            StreamFailure::Event { status, data } => CallFailure::error_event(status, data),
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
        },
        move |outcome: Outcome<CallFailure>| {
            let client_left = record::read(|entries| entries.client_left).unwrap_or(false);
            let (hooks, model_group, deployment, seen) = (
                hooks.clone(),
                model_group.clone(),
                deployment.clone(),
                seen.clone(),
            );
            async move {
                let charged = |counts| Charge::for_stream(counts, served_cost(), usage);
                let served = |charge| ServedCall {
                    model_group,
                    deployment,
                    response_id: seen.response_id.get().cloned(),
                    charge,
                    first_event: record::read(|entries| entries.first_event)
                        .flatten()
                        .or_else(|| seen.first_event.get().copied()),
                };
                let ending = match outcome {
                    Outcome::Ended(counts) if client_left => {
                        Ending::Disconnected(served(charged(counts)))
                    }
                    Outcome::Ended(counts) => Ending::Served(served(charged(counts))),
                    Outcome::Dropped(counts) => Ending::Disconnected(served(charged(counts))),
                    Outcome::Failed { counted, cause, .. } => Ending::StreamBroke {
                        charge: charged(counted),
                        cause,
                    },
                    Outcome::Abandoned => Ending::Abandoned,
                };
                end(&*hooks, ending).await;
            }
        },
    );
    chunks.push_stage(BlockWatcher::new(move |block| {
        seeing.see(block, response_id)
    }));
    chunks.push_stage(reporter);
}

#[cfg(test)]
mod tests {
    use litellm_cost::receipt::Receipt;
    use litellm_host::interceptors::{PricedCost, StreamMeter};
    use rstest::rstest;

    use super::*;
    use crate::{
        messages::read_event,
        observed_stream::{ObservedStream, Report, Stage},
        ocr::OcrAttempt,
        record::{CallRecord, test_deployment},
        stream_event::Reading,
    };

    /// Hooks that change nothing.
    struct Silent;

    impl CallHooks for Silent {
        async fn pre_call(
            &self,
            body: Map<String, Value>,
        ) -> Result<Map<String, Value>, HookError> {
            Ok(body)
        }

        async fn post_call_success(&self) -> Result<(), HookError> {
            Ok(())
        }

        async fn response_headers(&self) {}

        async fn log_success(&self) {}

        async fn log_failure(&self) {}
    }

    /// A stage before the hooks' own that reports the end of the stream until it is released, as
    /// the router's does while its cache answers.
    struct Reporting(Option<oneshot::Receiver<()>>);

    impl<E> Stage<E> for Reporting {
        fn reads(&self) -> bool {
            false
        }

        fn block(&mut self, _: &mut SseBlock, _: Option<&Reading>) -> Option<Report> {
            None
        }

        fn on_end(&mut self) -> Option<Report> {
            let released = self.0.take()?;
            Some(Box::pin(async move {
                let _ = released.await;
            }))
        }
    }

    #[rstest]
    #[case::while_the_provider_still_sends(true, Some(CallFailure::ClientDisconnected))]
    #[case::while_the_end_is_reported(false, None)]
    #[tokio::test]
    async fn a_stream_read_to_its_end_is_a_disconnect_only_when_its_client_left_before_the_end(
        #[case] left_before_the_end: bool,
        #[case] failure: Option<CallFailure>,
    ) {
        let leave = || record::write(|entries| entries.client_left = true).unwrap();
        let ended = record::scope(CallRecord::new(), async {
            let (release, released) = oneshot::channel();
            let mut chunks = ObservedStream::new(futures_util::stream::empty().boxed(), read_event)
                .with(Reporting(Some(released)));
            let served = ServedBy {
                model_group: "primary".to_owned(),
                deployment: test_deployment("a"),
            };
            watch_stream::<OcrAttempt<'static>, Silent>(&mut chunks, Arc::new(Silent), served);
            if left_before_the_end {
                leave();
            }
            assert!(futures_util::poll!(chunks.next()).is_pending());
            leave();
            release.send(()).unwrap();
            assert!(chunks.next().await.is_none());
            record::read(|entries| (entries.ended(), entries.failure.clone())).unwrap()
        })
        .await;

        assert_eq!(ended, (Some(record::Ended::Served), failure));
    }

    fn usage(counts: Counts) -> Option<ChatCompletionsUsage> {
        Some(counts.messages_usage())
    }

    fn priced(total: f64, output_tokens: Option<u64>) -> PricedCost {
        PricedCost {
            receipt: Receipt::of_total(total),
            service_tier: None,
            data_residency: None,
            output_tokens,
        }
    }

    fn meter(settled: Option<PricedCost>) -> Cost {
        let meter = StreamMeter::default();
        if let Some(priced) = settled {
            meter.settle(priced);
        }
        Cost::Metered(meter)
    }

    fn counted(output_tokens: u64) -> Counts {
        Counts {
            input_tokens: Some(3),
            output_tokens: Some(output_tokens),
            ..Counts::default()
        }
    }

    /// The charge's cost and the completion tokens of its usage.
    fn charged(charge: &Charge) -> (Option<f64>, Option<u64>) {
        let cost = match charge.cost.as_ref() {
            Some(Cost::Priced(priced)) => Some(priced.receipt.total),
            _ => None,
        };
        let completion = charge.usage.as_ref().map(|usage| usage.completion_tokens);
        (cost, completion)
    }

    #[rstest]
    #[case::a_settled_meter_prices_the_output_it_counted(
        Some(meter(Some(priced(0.5, Some(9))))),
        (Some(0.5), Some(9))
    )]
    #[case::a_meter_that_settled_nothing_charges_what_the_stream_told(
        Some(meter(None)),
        (None, Some(1))
    )]
    #[case::no_cost(None, (None, Some(1)))]
    fn a_streams_charge_reads_its_usage_and_its_cost_off_one_reading_of_the_meter(
        #[case] cost: Option<Cost>,
        #[case] expected: (Option<f64>, Option<u64>),
    ) {
        let charge = Charge::for_stream(counted(1), cost, usage);

        assert_eq!(charged(&charge), expected);
    }

    #[rstest]
    fn a_charge_keeps_the_price_it_read_when_the_meter_settles_later() {
        let unsettled = StreamMeter::default();

        let charge = Charge::for_stream(counted(1), Some(Cost::Metered(unsettled.clone())), usage);
        unsettled.settle(priced(0.5, Some(9)));

        assert_eq!(charged(&charge), (None, Some(1)));
    }
}
