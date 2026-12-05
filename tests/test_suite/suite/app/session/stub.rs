//! A typed `RealtimeProvider` the session cases drive (the same narrow D2 exception as the other
//! stubs: it plays the events a case pushes, only to drive turn billing and its control flow, and
//! imitates no provider's bytes; real-byte replays are the live case `e2e::p4_realtime_live`).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::money::Money;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::{
    Capabilities, CostBoundProvider, DeploymentView, FamilyPorts, FrozenRequest, ParamMatrix,
    Protocol, Provider, ProviderId, ProviderPorts, ResolvedCredentials, UpstreamError,
};
use litellm_ports::session::{
    ClientFrameBytes, HelperReply, HelperRequest, RealtimeHelper, RealtimeProvider, SessionOpen,
    UpstreamEvent, UpstreamSession,
};
use litellm_protocol::realtime::ServerEvent;
use rust_decimal::Decimal;
use serde_json::{Value, json};
use tokio::sync::mpsc;

pub(crate) const STUB_REALTIME: &str = "stubrealtime";

type Hook = Box<dyn Fn() -> BoxFuture<'static, ()> + Send + Sync>;
type Item = Result<UpstreamEvent, UpstreamError>;

/// What a case scripts for the upstream. The gateway arms window 0 before it connects, so a case
/// that waits for the armed window may push (or hang up) before the session is open: that is kept
/// for the next connect instead of being lost.
#[derive(Default)]
struct Feed {
    /// The open session's events.
    live: Option<mpsc::UnboundedSender<Item>>,
    /// Pushed while no session was open.
    early: Vec<Item>,
    /// A hang-up asked for while no session was open.
    hung_up: bool,
}

impl Feed {
    fn open(&self) -> Option<&mpsc::UnboundedSender<Item>> {
        self.live.as_ref().filter(|live| !live.is_closed())
    }
}

/// Opens sessions whose events a case pushes and whose frames and closing it records.
pub(crate) struct StubRealtimeProvider {
    /// The frames the gateway sent upstream, in order.
    pub(crate) sent: Arc<Mutex<Vec<Bytes>>>,
    /// Set when the gateway closed the upstream.
    pub(crate) closed: Arc<AtomicBool>,
    /// How long closing the upstream takes, so that an order of events can be told.
    pub(crate) close_delay_ms: Arc<AtomicU64>,
    pub(crate) connects: AtomicUsize,
    pub(crate) refuse: AtomicBool,
    on_connect: Mutex<Option<Hook>>,
    feed: Mutex<Feed>,
    /// The query and cap the last connect carried.
    pub(crate) opened: Mutex<Option<SessionOpenSeen>>,
    /// The helper calls the gateway sent upstream, in order.
    pub(crate) helpers: Mutex<Vec<HelperRequest>>,
    /// The body the next helper calls answer with.
    pub(crate) helper_body: Mutex<Bytes>,
    /// The audio this provider declares it sends itself for a response before client audio.
    pub(crate) injected_audio_seconds: AtomicU64,
}

#[derive(Debug, Clone)]
pub(crate) struct SessionOpenSeen {
    pub(crate) query: Vec<(String, String)>,
    pub(crate) cap: Option<u32>,
}

impl Default for StubRealtimeProvider {
    fn default() -> StubRealtimeProvider {
        StubRealtimeProvider {
            sent: Arc::default(),
            closed: Arc::default(),
            close_delay_ms: Arc::default(),
            connects: AtomicUsize::new(0),
            refuse: AtomicBool::new(false),
            on_connect: Mutex::new(None),
            feed: Mutex::new(Feed::default()),
            opened: Mutex::new(None),
            helpers: Mutex::new(Vec::new()),
            helper_body: Mutex::new(Bytes::new()),
            injected_audio_seconds: AtomicU64::new(0),
        }
    }
}

pub(crate) fn event(value: Value) -> ServerEvent {
    serde_json::from_value(value).unwrap()
}

impl StubRealtimeProvider {
    /// Runs `hook` when the gateway connects, before the session is handed over.
    pub(crate) fn on_connect(&self, hook: Hook) {
        *self
            .on_connect
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(hook);
    }

    pub(crate) fn push(&self, e: ServerEvent) {
        self.send(Ok(UpstreamEvent::Event(Box::new(e))));
    }

    pub(crate) fn push_json(&self, value: Value) {
        self.push(event(value));
    }

    fn send(&self, item: Item) {
        let mut feed = self.feed.lock().unwrap_or_else(PoisonError::into_inner);
        match feed.open() {
            Some(live) => {
                live.send(item).ok();
            }
            None => feed.early.push(item),
        }
    }

    /// The upstream drops the connection (the next one to open, when none is open yet).
    pub(crate) fn hang_up(&self) {
        let mut feed = self.feed.lock().unwrap_or_else(PoisonError::into_inner);
        if feed.open().is_some() {
            feed.live = None;
        } else {
            feed.hung_up = true;
        }
    }

    pub(crate) fn helper_calls(&self) -> Vec<HelperRequest> {
        self.helpers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub(crate) fn set_helper_body(&self, body: &str) {
        *self
            .helper_body
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Bytes::from(body.to_owned());
    }

    pub(crate) fn frames(&self) -> Vec<Value> {
        self.sent
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .filter_map(|frame| serde_json::from_slice(frame).ok())
            .collect()
    }

    pub(crate) fn ports(self: &Arc<StubRealtimeProvider>) -> ProviderPorts {
        ProviderPorts {
            chat: None,
            messages: None,
            responses: None,
            completions: None,
            embeddings: None,
            count_tokens: None,
            models: None,
            families: FamilyPorts {
                realtime: Some(Arc::clone(self) as Arc<dyn RealtimeProvider>),
                ..FamilyPorts::default()
            },
            bound: Arc::clone(self) as Arc<dyn CostBoundProvider>,
        }
    }
}

pub(crate) fn response_created() -> Value {
    json!({"type": "response.created", "response": {"id": "resp_1", "status": "in_progress"}})
}

pub(crate) fn response_done(usage: Value) -> Value {
    json!({"type": "response.done", "response": {"id": "resp_1", "status": "completed", "usage": usage}})
}

pub(crate) fn response_done_without_usage() -> Value {
    json!({"type": "response.done", "response": {"id": "resp_1", "status": "completed"}})
}

pub(crate) fn text_usage(input: u64, output: u64) -> Value {
    json!({
        "total_tokens": input + output, "input_tokens": input, "output_tokens": output,
        "input_token_details": {"text_tokens": input, "audio_tokens": 0},
        "output_token_details": {"text_tokens": output, "audio_tokens": 0},
    })
}

impl Provider for StubRealtimeProvider {
    fn id(&self) -> ProviderId {
        ProviderId(STUB_REALTIME.to_owned())
    }

    fn capabilities(&self, _: &DeploymentView<'_>) -> Capabilities {
        Capabilities {
            native: [Protocol::Chat].into_iter().collect(),
            params: ParamMatrix::default(),
            usage_source: BTreeMap::new(),
            max_batch: None,
            tokenizer: None,
            count_tokens_native: false,
            assistant_prefill: false,
        }
    }
}

impl CostBoundProvider for StubRealtimeProvider {
    fn bound(
        &self,
        _: &DeploymentView<'_>,
        _: &FrozenRequest,
        price: &PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        Ok(UpperBound {
            amount: Money::new(Decimal::new(1, 2)),
            units: BTreeMap::new(),
            price_version: *price,
        })
    }
}

impl RealtimeProvider for StubRealtimeProvider {
    fn injected_response_audio_seconds(&self) -> u64 {
        self.injected_audio_seconds.load(Ordering::SeqCst)
    }

    fn helper<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        request: HelperRequest,
    ) -> BoxFuture<'a, Result<HelperReply, UpstreamError>> {
        Box::pin(async move {
            let content_type = match request.helper {
                RealtimeHelper::Call => "application/sdp",
                RealtimeHelper::ClientSecret | RealtimeHelper::TranscriptionSession => {
                    "application/json"
                }
            };
            self.helpers
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(request);
            let body = self
                .helper_body
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone();
            Ok(HelperReply {
                status: 200,
                content_type: content_type.to_owned(),
                body,
            })
        })
    }

    fn connect<'a>(
        &'a self,
        _: &'a DeploymentView<'a>,
        _: &'a ResolvedCredentials,
        open: SessionOpen,
    ) -> BoxFuture<'a, Result<UpstreamSession, UpstreamError>> {
        Box::pin(async move {
            self.connects.fetch_add(1, Ordering::SeqCst);
            *self.opened.lock().unwrap_or_else(PoisonError::into_inner) = Some(SessionOpenSeen {
                query: open.query.clone(),
                cap: open.max_response_output_tokens.map(|cap| cap.get()),
            });
            let hook = self
                .on_connect
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .as_ref()
                .map(|hook| hook());
            if let Some(hook) = hook {
                hook.await;
            }
            if self.refuse.load(Ordering::SeqCst) {
                return Err(UpstreamError {
                    class: UpstreamErrorClass::Connection,
                    status: None,
                    provider_code: None,
                    retry_after: None,
                    sent: false,
                });
            }
            let (tx, rx) = mpsc::unbounded_channel();
            {
                let mut feed = self.feed.lock().unwrap_or_else(PoisonError::into_inner);
                for item in feed.early.drain(..) {
                    tx.send(item).ok();
                }
                feed.live = (!std::mem::take(&mut feed.hung_up)).then_some(tx);
            }
            let sent = Arc::clone(&self.sent);
            let sink = futures_util::sink::unfold((), move |(), frame: ClientFrameBytes| {
                let sent = Arc::clone(&sent);
                async move {
                    sent.lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .push(frame.0);
                    Ok::<(), UpstreamError>(())
                }
            });
            let closed = Arc::clone(&self.closed);
            let delay = Arc::clone(&self.close_delay_ms);
            Ok(UpstreamSession::new(
                Box::pin(sink),
                futures_util::stream::unfold(rx, |mut rx| async move {
                    rx.recv().await.map(|item| (item, rx))
                })
                .boxed(),
                move || {
                    Box::pin(async move {
                        tokio::time::sleep(Duration::from_millis(delay.load(Ordering::SeqCst)))
                            .await;
                        closed.store(true, Ordering::SeqCst);
                    })
                },
            ))
        })
    }
}
