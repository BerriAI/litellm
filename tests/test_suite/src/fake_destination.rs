//! A locally controllable integration destination (plan D11) and the minimal driver that posts
//! batches to it. The destination records every request it receives and answers as programmed;
//! it simulates no vendor, it only exercises the delivery framework's request, retry and
//! classification paths.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, Method, Request, StatusCode, header};
use axum::response::Response;
use axum::routing::post;
use bytes::Bytes;
use futures_util::future::BoxFuture;
use litellm_domain::integrations::{BatchPolicy, DeliveryError, IntegrationEvent, IntegrationKind};
use litellm_ports::egress::{DriverRegistry, EgressError};
use litellm_ports::integration::{ConfigError, DeliveryCx, ExportDriver, IntegrationDriver};
use tokio::sync::Notify;
use url::Url;

use crate::SupportError;

pub const INGEST_PATH: &str = "/ingest";

/// How the destination answers the next requests.
#[derive(Debug, Clone)]
pub enum Behavior {
    Ok,
    Status(u16),
    StatusRetryAfter(u16, String),
    Delay(Duration),
    /// 400 with `{"index": n}` while the batch holds the event, 200 otherwise.
    RejectEvent(String),
    /// 400 without an index while the batch holds any of the events, 200 otherwise.
    RejectBatchHolding {
        ids: Vec<String>,
        delay: Duration,
    },
    /// The steps for the next requests in order, the last one for every request after them.
    Script(Vec<Behavior>),
}

#[derive(Debug, Clone)]
pub struct Received {
    pub headers: HeaderMap,
    pub body: Bytes,
    pub event_ids: Vec<String>,
    /// The status the destination answered, 0 while the request is in flight.
    pub status: u16,
}

struct Shared {
    behavior: Mutex<Behavior>,
    received: Mutex<Vec<Received>>,
    inflight: AtomicUsize,
    max_inflight: AtomicUsize,
}

pub struct FakeDestination {
    addr: SocketAddr,
    shared: Arc<Shared>,
    task: tokio::task::JoinHandle<()>,
}

impl FakeDestination {
    pub async fn start() -> Result<Self, SupportError> {
        let listener = tokio::net::TcpListener::bind((IpAddr::V4(Ipv4Addr::LOCALHOST), 0)).await?;
        let addr = listener.local_addr()?;
        let shared = Arc::new(Shared {
            behavior: Mutex::new(Behavior::Ok),
            received: Mutex::new(Vec::new()),
            inflight: AtomicUsize::new(0),
            max_inflight: AtomicUsize::new(0),
        });
        let app = Router::new()
            .route(INGEST_PATH, post(ingest))
            .with_state(Arc::clone(&shared));
        let task = tokio::spawn(async move {
            if let Err(err) = axum::serve(listener, app).await {
                eprintln!("fake destination stopped: {err}");
            }
        });
        Ok(Self { addr, shared, task })
    }

    pub fn endpoint(&self) -> String {
        format!("http://{}{INGEST_PATH}", self.addr)
    }

    pub fn set(&self, behavior: Behavior) {
        *self
            .shared
            .behavior
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = behavior;
    }

    pub fn received(&self) -> Vec<Received> {
        self.shared
            .received
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The event ids of the requests the destination accepted, in arrival order.
    pub fn accepted_ids(&self) -> Vec<String> {
        self.received()
            .into_iter()
            .filter(|request| (200..300).contains(&request.status))
            .flat_map(|request| request.event_ids)
            .collect()
    }

    /// The event ids of every request, in arrival order.
    pub fn delivered_ids(&self) -> Vec<String> {
        self.received()
            .into_iter()
            .flat_map(|request| request.event_ids)
            .collect()
    }

    pub fn max_concurrent_requests(&self) -> usize {
        self.shared.max_inflight.load(Ordering::SeqCst)
    }
}

impl Drop for FakeDestination {
    fn drop(&mut self) {
        self.task.abort();
    }
}

struct Inflight(Arc<Shared>);

impl Inflight {
    fn enter(shared: &Arc<Shared>) -> Self {
        let now = shared.inflight.fetch_add(1, Ordering::SeqCst) + 1;
        shared.max_inflight.fetch_max(now, Ordering::SeqCst);
        Self(Arc::clone(shared))
    }
}

impl Drop for Inflight {
    fn drop(&mut self) {
        self.0.inflight.fetch_sub(1, Ordering::SeqCst);
    }
}

fn event_ids_of(body: &[u8]) -> Vec<String> {
    serde_json::from_slice::<Vec<serde_json::Value>>(body)
        .unwrap_or_default()
        .iter()
        .filter_map(|event| event.get("event_id")?.as_str().map(str::to_owned))
        .collect()
}

fn answer(status: u16, retry_after: Option<&str>, body: String) -> Response {
    let mut response = Response::new(Body::from(body));
    *response.status_mut() = StatusCode::from_u16(status).unwrap_or(StatusCode::OK);
    if let Some(value) = retry_after.and_then(|v| HeaderValue::from_str(v).ok()) {
        response.headers_mut().insert(header::RETRY_AFTER, value);
    }
    response
}

/// The behavior for the next request: a script hands out its steps in order and repeats the last.
fn next_behavior(shared: &Shared) -> Behavior {
    let mut current = shared
        .behavior
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    match &mut *current {
        Behavior::Script(steps) if steps.len() > 1 => steps.remove(0),
        Behavior::Script(steps) => steps.first().cloned().unwrap_or(Behavior::Ok),
        other => other.clone(),
    }
}

async fn respond(behavior: Behavior, event_ids: &[String]) -> Response {
    match behavior {
        Behavior::Ok => answer(200, None, String::new()),
        Behavior::Status(status) => answer(status, None, String::new()),
        Behavior::StatusRetryAfter(status, retry_after) => {
            answer(status, Some(&retry_after), String::new())
        }
        Behavior::Delay(delay) => {
            tokio::time::sleep(delay).await;
            answer(200, None, String::new())
        }
        Behavior::RejectEvent(id) => match event_ids.iter().position(|seen| *seen == id) {
            Some(index) => answer(400, None, format!("{{\"index\":{index}}}")),
            None => answer(200, None, String::new()),
        },
        Behavior::RejectBatchHolding { ids, delay } => {
            tokio::time::sleep(delay).await;
            if event_ids.iter().any(|seen| ids.contains(seen)) {
                answer(400, None, String::new())
            } else {
                answer(200, None, String::new())
            }
        }
        Behavior::Script(_) => answer(500, None, String::new()),
    }
}

async fn ingest(State(shared): State<Arc<Shared>>, headers: HeaderMap, body: Bytes) -> Response {
    let _inflight = Inflight::enter(&shared);
    let event_ids = event_ids_of(&body);
    let at = {
        let mut received = shared
            .received
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        received.push(Received {
            headers,
            body,
            event_ids: event_ids.clone(),
            status: 0,
        });
        received.len() - 1
    };
    let response = respond(next_behavior(&shared), &event_ids).await;
    if let Some(entry) = shared
        .received
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get_mut(at)
    {
        entry.status = response.status().as_u16();
    }
    response
}

/// Lets a test freeze the driver right after the destination accepted a batch, before the
/// framework learns it.
#[derive(Default)]
pub struct PauseGate {
    pub reached: Notify,
    pub proceed: Notify,
}

/// Posts each batch as a JSON array to `config.endpoint` and classifies the answer.
pub struct FakeDestinationDriver {
    policy: BatchPolicy,
    gate: Option<Arc<PauseGate>>,
    active: Arc<AtomicUsize>,
}

/// Counts a send for as long as its future lives, so a test sees a dropped send.
struct ActiveSend(Arc<AtomicUsize>);

impl ActiveSend {
    fn enter(counter: &Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::SeqCst);
        Self(Arc::clone(counter))
    }
}

impl Drop for ActiveSend {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl FakeDestinationDriver {
    pub fn new(policy: BatchPolicy) -> Self {
        Self {
            policy,
            gate: None,
            active: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// How many sends are in flight; a send whose future was dropped no longer counts.
    pub fn active_sends(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.active)
    }

    pub fn pausing_after_send(mut self, gate: Arc<PauseGate>) -> Self {
        self.gate = Some(gate);
        self
    }
}

fn classify(status: u16, headers: &HeaderMap, body: &[u8]) -> Result<(), DeliveryError> {
    match status {
        200..=299 => Ok(()),
        400 => Err(DeliveryError::PermanentEvent {
            index: serde_json::from_slice::<serde_json::Value>(body)
                .ok()
                .and_then(|v| v.get("index")?.as_u64())
                .and_then(|i| usize::try_from(i).ok()),
        }),
        408 | 429 | 500..=599 => Err(DeliveryError::Retryable {
            retry_after: headers
                .get(header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.parse::<u64>().ok())
                .map(Duration::from_secs),
        }),
        _ => Err(DeliveryError::PermanentBatch {
            reason: "destination_rejected",
        }),
    }
}

impl IntegrationDriver for FakeDestinationDriver {
    fn kind(&self) -> IntegrationKind {
        IntegrationKind::GenericApi
    }

    fn batch_policy(&self) -> BatchPolicy {
        self.policy
    }

    fn send<'a>(
        &'a self,
        cx: &'a DeliveryCx<'a>,
        batch: &'a [IntegrationEvent],
    ) -> BoxFuture<'a, Result<(), DeliveryError>> {
        Box::pin(async move {
            let _active = ActiveSend::enter(&self.active);
            let endpoint = cx
                .cfg
                .config
                .get("endpoint")
                .and_then(|v| v.as_str())
                .and_then(|v| Url::parse(v).ok())
                .ok_or(DeliveryError::PermanentBatch {
                    reason: "endpoint_missing",
                })?;
            let body = serde_json::to_vec(batch).map_err(|_| DeliveryError::PermanentBatch {
                reason: "unencodable_batch",
            })?;
            let mut request = Request::builder()
                .method(Method::POST)
                .uri(endpoint.as_str())
                .header(header::CONTENT_TYPE, "application/json");
            if let Some(token) = cx.cfg.secrets.get("token") {
                request =
                    request.header(header::AUTHORIZATION, format!("Bearer {}", token.expose()));
            }
            let request =
                request
                    .body(Bytes::from(body))
                    .map_err(|_| DeliveryError::PermanentBatch {
                        reason: "unbuildable_request",
                    })?;
            let response = cx.egress.send(request).await.map_err(|error| match error {
                EgressError::Policy | EgressError::Tls => DeliveryError::PermanentBatch {
                    reason: "destination_refused",
                },
                EgressError::Connect | EgressError::Timeout | EgressError::TooLarge => {
                    DeliveryError::Retryable { retry_after: None }
                }
            })?;
            classify(response.status, &response.headers, &response.body)?;
            if let Some(gate) = &self.gate {
                gate.reached.notify_one();
                gate.proceed.notified().await;
            }
            Ok(())
        })
    }

    fn validate<'a>(&'a self, _cx: &'a DeliveryCx<'a>) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async { Ok(()) })
    }
}

/// The registry that serves [`FakeDestinationDriver`] for `generic_api`.
pub struct FakeRegistry {
    driver: Arc<FakeDestinationDriver>,
}

impl FakeRegistry {
    pub fn new(driver: FakeDestinationDriver) -> Self {
        Self {
            driver: Arc::new(driver),
        }
    }
}

impl DriverRegistry for FakeRegistry {
    fn integration(&self, kind: IntegrationKind) -> Option<Arc<dyn IntegrationDriver>> {
        match kind {
            IntegrationKind::GenericApi => {
                Some(Arc::clone(&self.driver) as Arc<dyn IntegrationDriver>)
            }
        }
    }

    fn export(&self, _kind: IntegrationKind) -> Option<Arc<dyn ExportDriver>> {
        None
    }
}
