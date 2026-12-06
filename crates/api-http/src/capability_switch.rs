//! Endpoint families switched off in the bootstrap configuration (design §13, "功能开关": a new
//! endpoint family can be switched off on its own when it misbehaves). The gate sits in front of the
//! inference routes, so a refused request is neither authenticated nor admitted and nothing is
//! billed. The design names no error; the refusal is 503 `capability_disabled`, the status an
//! instance gives for a capability that is out of service.

use std::collections::BTreeSet;
use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{Extensions, StatusCode, header};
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
    VectorStores,
    Containers,
    Evals,
    Skills,
    Gemini,
    A2a,
    Passthrough,
}

impl EndpointFamily {
    /// Every family, in declaration order.
    pub const ALL: [EndpointFamily; 24] = [
        EndpointFamily::Chat,
        EndpointFamily::Completions,
        EndpointFamily::Messages,
        EndpointFamily::Embeddings,
        EndpointFamily::Responses,
        EndpointFamily::Realtime,
        EndpointFamily::Files,
        EndpointFamily::Batches,
        EndpointFamily::FineTuning,
        EndpointFamily::Images,
        EndpointFamily::Audio,
        EndpointFamily::Videos,
        EndpointFamily::Moderations,
        EndpointFamily::Rerank,
        EndpointFamily::Ocr,
        EndpointFamily::Assistants,
        EndpointFamily::Search,
        EndpointFamily::VectorStores,
        EndpointFamily::Containers,
        EndpointFamily::Evals,
        EndpointFamily::Skills,
        EndpointFamily::Gemini,
        EndpointFamily::A2a,
        EndpointFamily::Passthrough,
    ];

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
            EndpointFamily::VectorStores => "vector_stores",
            EndpointFamily::Containers => "containers",
            EndpointFamily::Evals => "evals",
            EndpointFamily::Skills => "skills",
            EndpointFamily::Gemini => "gemini",
            EndpointFamily::A2a => "a2a",
            EndpointFamily::Passthrough => "passthrough",
        }
    }
}

/// The segment that names the family: after `/openai` or `/harness/v1`, after the
/// `deployments/{model}` or `engines/{model}` of the Azure-style paths and after the version prefix.
/// Four shapes name their family without a leading segment of it: the file and batch routes under
/// a provider name (`/{provider}/v1/files`, `/{provider}/v1/batches`), the skills well-known documents (`skills` and
/// `agent-skills`), the Gemini live socket and the unprefixed Gemini methods (`/models/{model}:{method}`,
/// the same routes as `/v1beta/models/...`; the OpenAI model routes are only under `/v1`).
fn family_segment(path: &str) -> Option<&str> {
    let segments: Vec<&str> = path
        .split('/')
        .filter(|segment| !segment.is_empty())
        .collect();
    let mut rest: &[&str] = &segments;
    match rest {
        [_, "v1", "files", ..] => return Some("files"),
        [_, "v1", "batches", ..] => return Some("batches"),
        [".well-known", "skills" | "agent-skills", ..] => return Some("skills"),
        ["vertex_ai", "live", ..] => return Some("live"),
        ["models", _, ..] => return Some("v1beta"),
        _ => {}
    }
    if let ["openai", tail @ ..] | ["harness", "v1", tail @ ..] = rest {
        rest = tail;
    }
    if let ["deployments" | "engines", _, tail @ ..] = rest {
        rest = tail;
    }
    if let ["v1" | "v2", tail @ ..] = rest {
        rest = tail;
    }
    rest.first().copied()
}

/// The family `path` belongs to; `None` for every path that is not a switchable family (models,
/// utilities, health, management, and the registered passthrough endpoints, whose paths are
/// operator data: `passthrough::intercept` refuses those through [`is_off`]).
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
        "vector_stores" | "indexes" => EndpointFamily::VectorStores,
        "containers" => EndpointFamily::Containers,
        "evals" => EndpointFamily::Evals,
        "skills" => EndpointFamily::Skills,
        "v1beta" => EndpointFamily::Gemini,
        "a2a" | "agents" => EndpointFamily::A2a,
        "live" => EndpointFamily::Realtime,
        _ => return None,
    })
}

/// The switched-off families, carried on the request so that a layer inside the router can refuse
/// what the path alone does not name: the registered passthrough endpoints.
#[derive(Clone)]
struct Disabled(Arc<BTreeSet<EndpointFamily>>);

/// Whether the gate marked `family` as switched off for the request these extensions belong to.
pub(crate) fn is_off(extensions: &Extensions, family: EndpointFamily) -> bool {
    extensions
        .get::<Disabled>()
        .is_some_and(|off| off.0.contains(&family))
}

/// The refusal of a request of a switched-off family: 503 `capability_disabled`.
pub(crate) fn refusal(family: EndpointFamily) -> Response {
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

/// Refuses a request of a switched-off family with 503 `capability_disabled`, and marks every
/// other request with the switched-off set.
pub async fn gate(
    State(off): State<Arc<BTreeSet<EndpointFamily>>>,
    mut request: Request,
    next: Next,
) -> Response {
    let family = family_of(request.uri().path()).filter(|family| off.contains(family));
    if let Some(family) = family {
        return refusal(family);
    }
    request.extensions_mut().insert(Disabled(off));
    next.run(request).await
}
