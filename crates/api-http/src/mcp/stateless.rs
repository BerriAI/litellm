//! Session mode selection (design §8.10.5): a request that carries `Mcp-Session-Id` or is an
//! `initialize` takes the stateful path, every other request takes the stateless path that never
//! touches the session store. The two services sit behind [`Backend`] so that the stateful one can
//! be wrapped in a layer this crate knows nothing about.

use std::convert::Infallible;
use std::future::Future;
use std::pin::Pin;

use bytes::Bytes;
use http::{HeaderMap, Request, Response};
use http_body_util::Full;
use http_body_util::combinators::BoxBody;
use serde_json::Value;
use tower::{Service, ServiceExt};

pub type ResponseBody = BoxBody<Bytes, Infallible>;

pub const SESSION_HEADER: &str = "mcp-session-id";

pub type BackendFuture = Pin<Box<dyn Future<Output = Response<ResponseBody>> + Send>>;

/// A protocol service the routes dispatch to.
pub trait Backend: Send + Sync {
    fn call(&self, request: Request<Full<Bytes>>) -> BackendFuture;
}

pub struct ServiceBackend<S>(S);

impl<S> ServiceBackend<S> {
    pub fn new(service: S) -> ServiceBackend<S> {
        ServiceBackend(service)
    }
}

impl<S> Backend for ServiceBackend<S>
where
    S: Service<Request<Full<Bytes>>, Response = Response<ResponseBody>, Error = Infallible>
        + Clone
        + Send
        + Sync
        + 'static,
    S::Future: Send,
{
    fn call(&self, request: Request<Full<Bytes>>) -> BackendFuture {
        let service = self.0.clone();
        Box::pin(async move {
            match service.oneshot(request).await {
                Ok(response) => response,
                Err(never) => match never {},
            }
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionMode {
    Stateful,
    Stateless,
}

/// What the body of a POST is, as far as session handling cares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BodyKind {
    /// A single `initialize` request.
    Initialize,
    /// A batch with an `initialize` among its messages (never a session of its own).
    BatchWithInitialize,
    Other,
}

fn is_initialize(value: &Value) -> bool {
    value.get("method").and_then(Value::as_str) == Some("initialize")
}

pub fn body_kind(body: &[u8]) -> BodyKind {
    match serde_json::from_slice::<Value>(body) {
        Ok(Value::Array(items)) if items.iter().any(is_initialize) => BodyKind::BatchWithInitialize,
        Ok(value) if is_initialize(&value) => BodyKind::Initialize,
        _ => BodyKind::Other,
    }
}

pub fn has_session_header(headers: &HeaderMap) -> bool {
    headers.contains_key(SESSION_HEADER)
}

/// The path a request takes. An `initialize` is stateful whatever header it carries, because the
/// client never picks the id of its session.
pub fn select(headers: &HeaderMap, body: BodyKind) -> SessionMode {
    if matches!(body, BodyKind::Initialize | BodyKind::BatchWithInitialize)
        || has_session_header(headers)
    {
        return SessionMode::Stateful;
    }
    SessionMode::Stateless
}

/// The `protocolVersion` every `initialize` in `body` announces (one message or a batch).
pub fn initialize_versions(body: &[u8]) -> Vec<String> {
    let versions = |value: &Value| {
        is_initialize(value)
            .then(|| {
                value
                    .pointer("/params/protocolVersion")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            })
            .flatten()
    };
    match serde_json::from_slice::<Value>(body) {
        Ok(Value::Array(items)) => items.iter().filter_map(versions).collect(),
        Ok(value) => versions(&value).into_iter().collect(),
        Err(_) => Vec::new(),
    }
}
