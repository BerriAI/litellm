//! A programmable local guardrail vendor (plan D11) and the typed drivers and egress the
//! guardrail framework tests run against it. The vendor answers what a test scripted, records
//! every request it receives, and never imitates a real product.

use std::collections::VecDeque;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::Response;
use axum::serve::ListenerExt;
use bytes::Bytes;
use futures_util::future::BoxFuture;
use futures_util::stream;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::verdict::Verdict;
use litellm_domain::ids::CredentialId;
use litellm_domain::integrations::IntegrationScope;
use litellm_infra_guardrails_core::envelope;
use litellm_infra_guardrails_core::vendor_http::{VendorCall, secret_header_value};
use litellm_infra_http::{
    HttpClients, HttpConfig, HttpError, OutboundClient, PoolKey, TlsProfile, UrlPolicy,
};
use litellm_ports::egress::{Egress, EgressError, EgressProvider, EgressResponse};
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, ModeSet, ResolvedGuardrail,
    Unmetered,
};
use litellm_ports::integration::ConfigError;
use serde_json::{Value, json};
use url::Url;

use crate::SupportError;

/// What the vendor does with the next request.
#[derive(Debug, Clone)]
pub enum Behavior {
    Json(Value),
    Status(u16),
    Raw(Vec<u8>),
    Delayed(Duration, Box<Behavior>),
    /// Starts a body and breaks the connection before it ends.
    Truncated,
    /// Answers 302 pointing at `Location`.
    Redirect(String),
    /// Adds response headers to what the wrapped behavior answers.
    WithHeaders(Vec<(String, String)>, Box<Behavior>),
}

/// One request as the vendor saw it.
#[derive(Debug, Clone)]
pub struct Received {
    pub path: String,
    pub query: Option<String>,
    pub headers: HeaderMap,
    pub body: Bytes,
    /// Set when the request body could not be read to its end; `body` is then empty.
    pub body_error: Option<String>,
    pub at: Instant,
}

impl Received {
    /// The body as JSON. A body that was cut off or is not JSON fails with the reason, never as
    /// a bare parse error of an empty body.
    pub fn json(&self) -> Result<Value, String> {
        if let Some(error) = &self.body_error {
            return Err(format!(
                "the vendor did not receive the whole request body: {error}"
            ));
        }
        serde_json::from_slice(&self.body)
            .map_err(|error| format!("the request body is not JSON ({error}): {:?}", self.body))
    }
}

struct Inner {
    script: Mutex<VecDeque<Behavior>>,
    fallback: Mutex<Behavior>,
    received: Mutex<Vec<Received>>,
    connections: AtomicUsize,
}

/// Serves `127.0.0.1:0` until dropped. Behaviors scripted with `then` are used once each in
/// order, afterwards `always` applies (default: `{"action":"NONE"}`).
pub struct FakeGuardrailVendor {
    addr: SocketAddr,
    inner: Arc<Inner>,
    task: tokio::task::JoinHandle<()>,
}

fn locked<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

async fn respond(behavior: Behavior) -> Response {
    let mut behavior = behavior;
    let mut extra = Vec::new();
    let behavior = loop {
        match behavior {
            Behavior::Delayed(wait, next) => {
                tokio::time::sleep(wait).await;
                behavior = *next;
            }
            Behavior::WithHeaders(headers, next) => {
                extra.extend(headers);
                behavior = *next;
            }
            settled => break settled,
        }
    };
    let location = match &behavior {
        Behavior::Redirect(to) => Some(to.clone()),
        _ => None,
    };
    let (status, body) = match behavior {
        Behavior::Json(value) => (200, Body::from(value.to_string())),
        Behavior::Status(code) => (code, Body::from("{}")),
        Behavior::Raw(bytes) => (200, Body::from(bytes)),
        Behavior::Truncated => (
            200,
            Body::from_stream(stream::iter([
                Ok::<_, std::io::Error>(Bytes::from_static(b"{\"action\":")),
                Err(std::io::Error::other("vendor hung up")),
            ])),
        ),
        Behavior::Redirect(_) => (302, Body::empty()),
        Behavior::Delayed(..) | Behavior::WithHeaders(..) => (500, Body::empty()),
    };
    let mut response = Response::new(body);
    *response.status_mut() = StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY);
    if let Some(location) = location.and_then(|to| header::HeaderValue::from_str(&to).ok()) {
        response.headers_mut().insert(header::LOCATION, location);
    }
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        header::HeaderValue::from_static("application/json"),
    );
    for (name, value) in extra {
        if let (Ok(name), Ok(value)) = (
            header::HeaderName::from_bytes(name.as_bytes()),
            header::HeaderValue::from_str(&value),
        ) {
            response.headers_mut().insert(name, value);
        }
    }
    response
}

async fn handle(State(inner): State<Arc<Inner>>, request: Request) -> Response {
    let (parts, body) = request.into_parts();
    let (body, body_error) = match axum::body::to_bytes(body, 8 * 1024 * 1024).await {
        Ok(body) => (body, None),
        Err(error) => (Bytes::new(), Some(error.to_string())),
    };
    locked(&inner.received).push(Received {
        path: parts.uri.path().to_owned(),
        query: parts.uri.query().map(str::to_owned),
        headers: parts.headers,
        body,
        body_error,
        at: Instant::now(),
    });
    let next = locked(&inner.script).pop_front();
    let behavior = next.unwrap_or_else(|| locked(&inner.fallback).clone());
    respond(behavior).await
}

impl FakeGuardrailVendor {
    pub async fn start() -> Result<FakeGuardrailVendor, SupportError> {
        let listener = tokio::net::TcpListener::bind((IpAddr::V4(Ipv4Addr::LOCALHOST), 0)).await?;
        let addr = listener.local_addr()?;
        let inner = Arc::new(Inner {
            script: Mutex::new(VecDeque::new()),
            fallback: Mutex::new(Behavior::Json(json!({"action": "NONE"}))),
            received: Mutex::new(Vec::new()),
            connections: AtomicUsize::new(0),
        });
        let counter = Arc::clone(&inner);
        let listener = listener.tap_io(move |_| {
            counter.connections.fetch_add(1, Ordering::SeqCst);
        });
        let app = Router::new()
            .fallback(handle)
            .with_state(Arc::clone(&inner));
        let task = tokio::spawn(async move {
            if let Err(err) = axum::serve(listener, app).await {
                eprintln!("fake guardrail vendor stopped: {err}");
            }
        });
        Ok(FakeGuardrailVendor { addr, inner, task })
    }

    pub fn base(&self) -> Result<Url, SupportError> {
        Ok(Url::parse(&format!("http://{}/api", self.addr))?)
    }

    pub fn then(&self, behavior: Behavior) -> &FakeGuardrailVendor {
        locked(&self.inner.script).push_back(behavior);
        self
    }

    pub fn always(&self, behavior: Behavior) -> &FakeGuardrailVendor {
        *locked(&self.inner.fallback) = behavior;
        self
    }

    pub fn requests(&self) -> Vec<Received> {
        locked(&self.inner.received).clone()
    }

    pub fn connections(&self) -> usize {
        self.inner.connections.load(Ordering::SeqCst)
    }
}

impl Drop for FakeGuardrailVendor {
    fn drop(&mut self) {
        self.task.abort();
    }
}

struct LoopbackEgress {
    client: OutboundClient,
}

fn egress_error(err: &HttpError) -> EgressError {
    match err {
        HttpError::Policy(_) | HttpError::OriginMismatch { .. } => EgressError::Policy,
        HttpError::Timeout => EgressError::Timeout,
        HttpError::BodyTooLarge { .. } => EgressError::TooLarge,
        HttpError::Tls(_) => EgressError::Tls,
        HttpError::Connect(_)
        | HttpError::Build(_)
        | HttpError::Request(_)
        | HttpError::Transport(_) => EgressError::Connect,
    }
}

impl Egress for LoopbackEgress {
    fn send<'a>(
        &'a self,
        req: axum::http::Request<Bytes>,
    ) -> BoxFuture<'a, Result<EgressResponse, EgressError>> {
        Box::pin(async move {
            let response = self.client.send(req).await.map_err(|e| egress_error(&e))?;
            let status = response.status.as_u16();
            let headers = response.headers.clone();
            let body = response
                .bytes_limited(4 * 1024 * 1024)
                .await
                .map_err(|e| egress_error(&e))?;
            Ok(EgressResponse {
                status,
                headers,
                body,
            })
        })
    }
}

/// Hands out an egress on its own freshly built client pool per call, so every call that
/// connects does so on a new connection. Loopback is allowed, nothing else internal.
#[derive(Default)]
pub struct LoopbackEgressProvider {
    provided: AtomicUsize,
}

impl LoopbackEgressProvider {
    pub fn new() -> LoopbackEgressProvider {
        LoopbackEgressProvider::default()
    }

    pub fn provided(&self) -> usize {
        self.provided.load(Ordering::SeqCst)
    }
}

fn egress_with(endpoint: &Url, policy: UrlPolicy) -> Result<Arc<dyn Egress>, EgressError> {
    let origin = PoolKey::origin_of(endpoint).ok_or(EgressError::Policy)?;
    let clients = HttpClients::new(HttpConfig::default()).map_err(|_| EgressError::Connect)?;
    let client = clients
        .client(
            PoolKey {
                purpose: "guardrail-test".to_owned(),
                origin,
                tls: TlsProfile::Default,
                credential: None,
            },
            policy,
        )
        .map_err(|e| egress_error(&e))?;
    Ok(Arc::new(LoopbackEgress { client }))
}

impl EgressProvider for LoopbackEgressProvider {
    fn egress_for(
        &self,
        _scope: &IntegrationScope,
        endpoint: &Url,
        _credential: Option<CredentialId>,
    ) -> Result<Arc<dyn Egress>, EgressError> {
        self.provided.fetch_add(1, Ordering::SeqCst);
        let loopback = "127.0.0.0/8".parse().map_err(|_| EgressError::Policy)?;
        egress_with(endpoint, UrlPolicy::with_allowed(vec![loopback]))
    }
}

/// A real vendor over the public internet: every internal address is refused, as in production.
#[derive(Debug, Default)]
pub struct PublicEgressProvider;

impl EgressProvider for PublicEgressProvider {
    fn egress_for(
        &self,
        _scope: &IntegrationScope,
        endpoint: &Url,
        _credential: Option<CredentialId>,
    ) -> Result<Arc<dyn Egress>, EgressError> {
        egress_with(endpoint, UrlPolicy::public_only())
    }
}

/// The path every `VendorEnvelopeDriver` request goes to, below the vendor base.
pub const ENVELOPE_PATH: &str = "/check";
/// The header carrying the vendor key.
pub const KEY_HEADER: &str = "x-api-key";

/// A driver shaped like the hosted ones: POST the texts to `api_base + ENVELOPE_PATH` with the
/// `api_key` secret, read the verdict envelope.
pub struct VendorEnvelopeDriver;

impl GuardrailDriver for VendorEnvelopeDriver {
    fn name(&self) -> &'static str {
        "test_vendor_envelope"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&Mode::ALL)
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            modify: true,
            flag: true,
            ..Capabilities::default()
        }
    }

    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Unmetered(Unmetered::InProcess)
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(async move {
            let base = cx
                .cfg
                .config
                .get("api_base")
                .and_then(Value::as_str)
                .and_then(|raw| Url::parse(raw).ok())
                .ok_or(DriverFailure::Error)?;
            let key = cx.cfg.secrets.get("api_key").ok_or(DriverFailure::Error)?;
            let texts: Vec<&str> = cx.input.texts.iter().map(|t| t.text.as_str()).collect();
            let answer = VendorCall::new(cx.egress, &base)
                .header(
                    axum::http::header::HeaderName::from_static(KEY_HEADER),
                    secret_header_value(key)?,
                )
                .post_json(ENVELOPE_PATH, &json!({ "texts": texts }))
                .await?;
            envelope::parse(&answer)?.into_verdict(self.name(), cx.input)
        })
    }

    fn validate<'a>(
        &'a self,
        _cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async { Ok(()) })
    }
}
