//! `POST /v1/guardrails/{name}/apply` (design §8.20.7). The edge authenticates the caller as an
//! inference caller, reads the body under a fixed limit and renders. Which guardrail the caller
//! may use, its key scope and its billing are decided by `litellm-app`; the body cannot name a
//! credential or an endpoint, and an unknown field in it is refused.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::Arc;

use axum::Router;
use axum::body::to_bytes;
use axum::extract::{ConnectInfo, Path, Request, State};
use axum::response::Response;
use axum::routing::post;
use litellm_app::error::AppError;
use litellm_app::guardrails::apply::{
    ApplyMessage, ApplyOutcome, ApplyRequest, GuardrailApply, InputType,
};
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_domain::guardrails::verdict::Detection;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::auth::credentials;
use crate::client_ip::{TrustedProxies, request_context};
use crate::error::{ErrorProtocol, ratelimit_headers};
use crate::inference::fail;
use crate::ops::json_response;

/// The largest accepted request body: the checked text is bounded by the use case, this only
/// bounds what is read before it can be judged.
pub const MAX_BODY_BYTES: usize = 2_097_152;
const ROUTE: &str = "/v1/guardrails/{name}/apply";

pub struct ApplyGuardrailApi<A: ApiAuthentication> {
    pub auth: Arc<A>,
    pub apply: Arc<dyn GuardrailApply>,
    pub trusted_proxies: TrustedProxies,
    pub identity_header_names: Vec<String>,
    pub webhook_header_names: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Body {
    guardrail_name: Option<String>,
    text: Option<String>,
    texts: Option<Vec<String>>,
    messages: Option<Vec<Message>>,
    input_type: InputKind,
    language: Option<String>,
    entities: Option<Vec<String>>,
    metadata: Option<BTreeMap<String, String>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Message {
    role: String,
    content: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum InputKind {
    Request,
    Response,
}

impl Body {
    fn into_request(self) -> Result<ApplyRequest, AppError> {
        if self.text.is_some() && self.texts.is_some() {
            return Err(AppError::InvalidRequest {
                reason: "send text or texts, not both".to_owned(),
            });
        }
        Ok(ApplyRequest {
            guardrail_name: self.guardrail_name,
            texts: self
                .text
                .map(|text| vec![text])
                .or(self.texts)
                .unwrap_or_default(),
            messages: self
                .messages
                .unwrap_or_default()
                .into_iter()
                .map(|message| ApplyMessage {
                    role: message.role,
                    content: message.content,
                })
                .collect(),
            input_type: match self.input_type {
                InputKind::Request => InputType::Request,
                InputKind::Response => InputType::Response,
            },
            language: self.language,
            entities: self.entities,
            metadata: self.metadata.unwrap_or_default(),
        })
    }
}

fn detection_json(detection: &Detection) -> Value {
    json!({
        "categories": detection.categories.iter().map(|c| c.as_str()).collect::<Vec<_>>(),
        "score": detection.score.map(|score| score.get()),
        "entities": detection
            .entities
            .iter()
            .map(|e| json!({ "type": e.entity_type.as_str(), "count": e.count }))
            .collect::<Vec<_>>(),
    })
}

fn outcome_response(outcome: &ApplyOutcome) -> Response {
    let mut response = json_response(
        http::StatusCode::OK,
        &json!({
            "response_text": outcome.texts.first(),
            "texts": outcome.texts,
            "verdict": outcome.verdict.as_str(),
            "guardrail": {
                "name": outcome.guardrail.name,
                "id": outcome.guardrail.id.to_string(),
            },
            "detection": outcome.detection.as_ref().map(detection_json),
        }),
    );
    response
        .headers_mut()
        .extend(ratelimit_headers(&outcome.ratelimit));
    response
}

async fn serve<A: ApiAuthentication + 'static>(
    State(api): State<Arc<ApplyGuardrailApi<A>>>,
    Path(name): Path<String>,
    req: Request,
) -> Response {
    let refuse = |error: AppError| fail(&error, ErrorProtocol::OpenAi);
    let (parts, body) = req.into_parts();
    let creds = match credentials(&parts.headers) {
        Ok(creds) => creds,
        Err(error) => return refuse(error.into()),
    };
    let Some(peer) = parts
        .extensions
        .get::<ConnectInfo<SocketAddr>>()
        .map(|connected| connected.0)
    else {
        return refuse(AppError::Internal("the peer address is not available"));
    };
    let ctx = request_context(
        &parts,
        peer,
        &api.trusted_proxies,
        ROUTE,
        &api.identity_header_names,
        &api.webhook_header_names,
    );
    let principal = match api.auth.authenticate_inference(creds.as_ref(), &ctx).await {
        Ok(principal) => principal,
        Err(error) => return refuse(error.into()),
    };
    let bytes = match to_bytes(body, MAX_BODY_BYTES).await {
        Ok(bytes) => bytes,
        Err(_) => {
            return refuse(AppError::PayloadTooLarge {
                limit_bytes: MAX_BODY_BYTES,
            });
        }
    };
    let request = match serde_json::from_slice::<Body>(&bytes) {
        Ok(body) => body.into_request(),
        Err(_) => Err(AppError::InvalidRequest {
            reason: "the body is not a valid apply request".to_owned(),
        }),
    };
    let outcome = match request {
        Ok(request) => api.apply.apply(&principal, &name, request).await,
        Err(error) => Err(error),
    };
    match outcome {
        Ok(outcome) => outcome_response(&outcome),
        Err(error) => refuse(error),
    }
}

pub fn router<A: ApiAuthentication + 'static>(api: ApplyGuardrailApi<A>) -> Router {
    Router::new()
        .route(ROUTE, post(serve::<A>))
        .with_state(Arc::new(api))
}
