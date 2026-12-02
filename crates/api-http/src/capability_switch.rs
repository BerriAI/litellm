//! Endpoint families switched off in the bootstrap configuration (design §13, "功能开关": a new
//! endpoint family can be switched off on its own when it misbehaves). The gate sits in front of the
//! inference routes, so a refused request is neither authenticated nor admitted and nothing is
//! billed. The design names no error; the refusal is 503 `capability_disabled`, the status an
//! instance gives for a capability that is out of service.

use std::collections::BTreeSet;
use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{StatusCode, header};
use axum::middleware::Next;
use axum::response::Response;
use serde::Deserialize;

/// A family of endpoints that can be switched off as a whole.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EndpointFamily {
    Chat,
    Completions,
    Messages,
    Embeddings,
    Responses,
    Realtime,
    Files,
    Batches,
    FineTuning,
    Images,
    Audio,
    Videos,
    Moderations,
    Rerank,
    Ocr,
    Assistants,
    Search,
}

impl EndpointFamily {
    /// The name used in the configuration.
    pub fn name(self) -> &'static str {
        match self {
            EndpointFamily::Chat => "chat",
            EndpointFamily::Completions => "completions",
            EndpointFamily::Messages => "messages",
            EndpointFamily::Embeddings => "embeddings",
            EndpointFamily::Responses => "responses",
            EndpointFamily::Realtime => "realtime",
            EndpointFamily::Files => "files",
            EndpointFamily::Batches => "batches",
            EndpointFamily::FineTuning => "fine_tuning",
            EndpointFamily::Images => "images",
            EndpointFamily::Audio => "audio",
            EndpointFamily::Videos => "videos",
            EndpointFamily::Moderations => "moderations",
            EndpointFamily::Rerank => "rerank",
            EndpointFamily::Ocr => "ocr",
            EndpointFamily::Assistants => "assistants",
            EndpointFamily::Search => "search",
        }
    }
}

/// The segment that names the family: after `/openai`, after the `deployments/{model}` or
/// `engines/{model}` of the Azure-style paths and after the version prefix.
fn family_segment(path: &str) -> Option<&str> {
    let mut segments = path.split('/').filter(|segment| !segment.is_empty());
    let mut first = segments.next()?;
    if first == "openai" {
        first = segments.next()?;
    }
    if first == "deployments" || first == "engines" {
        segments.next()?;
        first = segments.next()?;
    }
    if first == "v1" || first == "v2" {
        first = segments.next()?;
    }
    Some(first)
}

/// The family `path` belongs to; `None` for every path that is not a switchable family (models,
/// utilities, health, management, passthrough).
pub fn family_of(path: &str) -> Option<EndpointFamily> {
    Some(match family_segment(path)? {
        "chat" => EndpointFamily::Chat,
        "completions" => EndpointFamily::Completions,
        "messages" => EndpointFamily::Messages,
        "embeddings" => EndpointFamily::Embeddings,
        "responses" => EndpointFamily::Responses,
        "realtime" => EndpointFamily::Realtime,
        "files" => EndpointFamily::Files,
        "batches" => EndpointFamily::Batches,
        "fine_tuning" => EndpointFamily::FineTuning,
        "images" => EndpointFamily::Images,
        "audio" => EndpointFamily::Audio,
        "videos" => EndpointFamily::Videos,
        "moderations" => EndpointFamily::Moderations,
        "rerank" => EndpointFamily::Rerank,
        "ocr" => EndpointFamily::Ocr,
        "assistants" | "threads" => EndpointFamily::Assistants,
        "search" => EndpointFamily::Search,
        _ => return None,
    })
}

/// Refuses a request of a switched-off family with 503 `capability_disabled`.
pub async fn gate(
    State(off): State<Arc<BTreeSet<EndpointFamily>>>,
    request: Request,
    next: Next,
) -> Response {
    let Some(family) = family_of(request.uri().path()).filter(|family| off.contains(family)) else {
        return next.run(request).await;
    };
    tracing::warn!(event = "capability_disabled", family = family.name());
    let body = serde_json::json!({
        "error": {
            "message": format!("the {} endpoints are switched off on this gateway", family.name()),
            "type": "service_unavailable",
            "code": "capability_disabled",
        }
    });
    let mut response = Response::new(Body::from(body.to_string()));
    *response.status_mut() = StatusCode::SERVICE_UNAVAILABLE;
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        header::HeaderValue::from_static("application/json"),
    );
    response
}
