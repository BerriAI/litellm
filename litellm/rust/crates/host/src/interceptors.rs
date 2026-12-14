use std::future::Future;
use std::sync::{Arc, OnceLock};

use bytes::Bytes;
use serde_json::Value;

/// The provider request as it is about to leave, offered to the host for rewriting.
#[derive(Clone, Debug, PartialEq)]
pub struct WireRequest {
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: Value,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetryReason {
    ThinkingSignature,
    ToolUseIdRename,
    StrictTools { dropped: usize },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecoveredProviderError {
    pub attempt: usize,
    pub status_code: u16,
    pub trigger: String,
    pub error_type: Option<String>,
    pub error_message: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RetriedRequest {
    pub reasons: Vec<RetryReason>,
    pub body: Value,
    pub recovered_error: Option<RecoveredProviderError>,
}

/// What the route knows about the request it is sending, for a host that logs it. The
/// route owns these facts; a host reads them beside the wire request and never rewrites
/// them.
#[derive(Clone, Debug, PartialEq)]
pub struct RequestContext {
    pub model: String,
    pub custom_llm_provider: String,
    /// The route's parameters before the provider transformation.
    pub optional_params: Value,
    /// Optional-param names that carry credentials and must be redacted when logged.
    pub secret_fields: Vec<String>,
    /// The credential the route resolved for the provider call.
    pub api_key: Option<litellm_secret_value::SecretValue>,
    /// Whether the host's own HTTP client sends the request, timing the exchange itself.
    pub host_transport: bool,
    /// What the route did to the request's prompt cache.
    pub prompt_cache: PromptCache,
}

/// What a route did to a request's prompt cache, for a host that logs or reports on it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PromptCache {
    /// The breakpoints the route put on the request from the deployment's injection points,
    /// none of them the caller's.
    pub breakpoints_added: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawResponse {
    pub body: String,
    /// The provider's HTTP exchange, when the route forwards it to logging.
    pub head: Option<ResponseHead>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResponseHead {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub sent_body: Bytes,
    pub streamed: bool,
}

impl RawResponse {
    pub fn new(body: String) -> Self {
        Self { body, head: None }
    }

    #[must_use]
    pub fn with_head(self, head: ResponseHead) -> Self {
        Self {
            head: Some(head),
            ..self
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProviderIdentity {
    pub model: String,
    pub provider: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResultSource {
    Provider,
    Cache { key: String },
    Host,
}

/// What the call cost, settled once by the route. A host records it; it never re-derives it.
#[derive(Clone, Debug, PartialEq)]
pub enum Cost {
    /// The amount the provider itself billed, taken from its response.
    Reported { amount: serde_json::Number },
    /// The route priced the finished call from its usage.
    Priced(Box<PricedCost>),
    /// A stream the route prices once its usage is final. The host reads the meter after the stream ends.
    Metered(StreamMeter),
    /// Served from the cache, so nothing was billed.
    CacheHit,
    /// No provider figure: the host estimates from usage and its price table.
    Deferred,
}

/// A call the route priced: its receipt and the call facts a host stores beside it, as the call stated them
#[derive(Clone, Debug, PartialEq)]
pub struct PricedCost {
    pub receipt: litellm_cost::receipt::Receipt,
    /// The billable tier resolved from the served and requested tiers, `None` for standard pricing
    pub service_tier: Option<String>,
    pub data_residency: Option<String>,
    /// The output tokens a stream was priced at: its final usage's, or the route's own count for one that ended before
    /// its final usage in place of the placeholder the stream reported. `None` for a complete answer
    pub output_tokens: Option<u64>,
}

/// A stream's route-settled price and, when its provider supplied no usage, a route-owned
/// estimator for the token counts the host assembles after the stream ends.
#[derive(Clone, Default)]
pub struct StreamMeter(Arc<StreamMeterState>);

type EstimatedPrice = dyn Fn(u64, u64) -> Option<PricedCost> + Send + Sync;

#[derive(Default)]
struct StreamMeterState {
    settled: OnceLock<PricedCost>,
    estimated: OnceLock<Box<EstimatedPrice>>,
}

impl StreamMeter {
    /// Keeps the first price, so a later event never replaces one the host may already have read
    pub fn settle(&self, priced: PricedCost) {
        let _ = self.0.settled.set(priced);
    }

    pub fn settled_cost(&self) -> Option<&PricedCost> {
        self.0.settled.get()
    }

    /// Keeps the route's pricing identity for a stream whose provider reported no usage.
    pub fn set_estimator(
        &self,
        price: impl Fn(u64, u64) -> Option<PricedCost> + Send + Sync + 'static,
    ) {
        let _ = self.0.estimated.set(Box::new(price));
    }

    /// Whether the route offered to price the host's estimated counts.
    pub fn has_estimator(&self) -> bool {
        self.0.estimated.get().is_some()
    }

    /// Prices counts the host assembled when the provider supplied no usage.
    pub fn price_estimated(&self, prompt: u64, completion: u64) -> Option<&PricedCost> {
        if let Some(priced) = self.settled_cost() {
            return Some(priced);
        }
        let priced = self.0.estimated.get()?(prompt, completion)?;
        self.settle(priced);
        self.settled_cost()
    }
}

impl std::fmt::Debug for StreamMeter {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_tuple("StreamMeter")
            .field(&self.settled_cost().map(|priced| priced.receipt.total))
            .finish()
    }
}

/// Two meters are equal when they are the same meter
impl PartialEq for StreamMeter {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Cost {
    pub fn settle(source: &ResultSource, reported: Option<serde_json::Number>) -> Self {
        match (source, reported) {
            (ResultSource::Cache { .. }, _) => Self::CacheHit,
            (ResultSource::Host, _) => Self::Deferred,
            (ResultSource::Provider, Some(amount)) => Self::Reported { amount },
            (ResultSource::Provider, None) => Self::Deferred,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExecutionFacts {
    pub provider: ProviderIdentity,
    pub source: ResultSource,
    pub cost: Cost,
}

pub trait Interceptors<E>: Send + Sync {
    fn result_ready(&self, _facts: ExecutionFacts) -> impl Future<Output = Result<(), E>> + Send {
        async { Ok(()) }
    }

    fn before_provider_request(
        &self,
        wire: WireRequest,
        context: RequestContext,
    ) -> impl Future<Output = Result<WireRequest, E>> + Send;

    fn after_provider_response(
        &self,
        raw: RawResponse,
    ) -> impl Future<Output = Result<(), E>> + Send;

    fn provider_request_retried(
        &self,
        _retry: RetriedRequest,
    ) -> impl Future<Output = Result<(), E>> + Send {
        async { Ok(()) }
    }
}

impl<E, T: Interceptors<E> + ?Sized> Interceptors<E> for &T {
    fn result_ready(&self, facts: ExecutionFacts) -> impl Future<Output = Result<(), E>> + Send {
        (**self).result_ready(facts)
    }

    fn before_provider_request(
        &self,
        wire: WireRequest,
        context: RequestContext,
    ) -> impl Future<Output = Result<WireRequest, E>> + Send {
        (**self).before_provider_request(wire, context)
    }

    fn after_provider_response(
        &self,
        raw: RawResponse,
    ) -> impl Future<Output = Result<(), E>> + Send {
        (**self).after_provider_response(raw)
    }

    fn provider_request_retried(
        &self,
        retry: RetriedRequest,
    ) -> impl Future<Output = Result<(), E>> + Send {
        (**self).provider_request_retried(retry)
    }
}

impl<E> Interceptors<E> for () {
    async fn before_provider_request(
        &self,
        wire: WireRequest,
        _: RequestContext,
    ) -> Result<WireRequest, E> {
        Ok(wire)
    }

    async fn after_provider_response(&self, _: RawResponse) -> Result<(), E> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;

    use serde_json::json;

    use super::*;
    use crate::protocol::InterceptRequest;
    use crate::{
        machine::{CallMachine, Machine, MachineFault, MachineStep},
        protocol::{HostRequest, Protocol},
    };

    struct Unit;

    #[derive(Clone, Debug)]
    struct Fault;

    impl Protocol for Unit {
        type Response = (WireRequest, ());
        type Error = Fault;
        type Request = ();
        type HostCall = Infallible;
        type Chunk = Infallible;
        type StreamHead = Infallible;
    }

    impl From<MachineFault> for Fault {
        fn from(_: MachineFault) -> Self {
            Fault
        }
    }

    fn wire(url: &str) -> WireRequest {
        WireRequest {
            url: url.into(),
            headers: Vec::new(),
            body: json!({}),
        }
    }

    fn context() -> RequestContext {
        RequestContext {
            model: "m".into(),
            custom_llm_provider: "p".into(),
            optional_params: json!({}),
            secret_fields: Vec::new(),
            api_key: None,
            host_transport: false,
            prompt_cache: Default::default(),
        }
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn the_channel_yields_each_hook_as_its_op_and_returns_the_answer() {
        let mut machine = CallMachine::<Unit>::new(None, |channel| {
            Box::pin(async move {
                let sent = Interceptors::before_provider_request(
                    &channel.interceptors,
                    wire("prepared"),
                    context(),
                )
                .await?;
                Interceptors::after_provider_response(
                    &channel.interceptors,
                    RawResponse::new("raw".into()),
                )
                .await?;
                Ok((sent, ()))
            })
        });

        let Ok(MachineStep::Suspended(HostRequest::Intercept(
            InterceptRequest::BeforeProviderRequest { wire, reply, .. },
        ))) = machine.resume().await
        else {
            panic!("before_provider_request yields BeforeSend");
        };
        assert_eq!(wire.url, "prepared");
        reply.send(WireRequest {
            url: "rewritten".into(),
            ..*wire
        });

        let Ok(MachineStep::Suspended(HostRequest::Intercept(
            InterceptRequest::AfterProviderResponse { raw, reply },
        ))) = machine.resume().await
        else {
            panic!("on_event yields Emit");
        };
        assert_eq!(raw.body, "raw");
        reply.send(Ok(()));

        let Ok(MachineStep::Complete((sent, ()))) = machine.resume().await else {
            panic!("the call completes with the answers");
        };
        assert_eq!(sent.url, "rewritten");
    }

    fn priced(total: f64) -> PricedCost {
        PricedCost {
            receipt: litellm_cost::receipt::Receipt::of_total(total),
            service_tier: None,
            data_residency: None,
            output_tokens: None,
        }
    }

    #[rstest::rstest]
    fn a_meter_keeps_its_first_price_for_every_clone_of_it() {
        let meter = StreamMeter::default();
        let held = meter.clone();
        assert_eq!(held.settled_cost(), None);

        meter.settle(priced(0.5));
        held.settle(priced(9.0));

        assert_eq!(held.settled_cost(), Some(&priced(0.5)));
        assert_eq!(Cost::Metered(held), Cost::Metered(meter));
        assert_ne!(
            Cost::Metered(StreamMeter::default()),
            Cost::Metered(StreamMeter::default())
        );
    }

    #[rstest::rstest]
    #[case::cache(ResultSource::Cache { key: "k".into() }, Some(1), Cost::CacheHit)]
    #[case::host(ResultSource::Host, Some(1), Cost::Deferred)]
    #[case::reported(ResultSource::Provider, Some(1), Cost::Reported { amount: 1.into() })]
    #[case::unreported(ResultSource::Provider, None, Cost::Deferred)]
    fn settle_leaves_pricing_to_the_route(
        #[case] source: ResultSource,
        #[case] reported: Option<u64>,
        #[case] expected: Cost,
    ) {
        assert_eq!(Cost::settle(&source, reported.map(Into::into)), expected);
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn no_hooks_pass_the_wire_request_through() {
        let sent = Interceptors::<Fault>::before_provider_request(&(), wire("prepared"), context())
            .await
            .unwrap();
        assert_eq!(sent.url, "prepared");
    }
}
