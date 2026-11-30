//! The gateway's own `/v1/utils/*` tool endpoints (design §8.2, appendix A.4.1): the request
//! preview and the parameter support of a model group, and the input of the token counter. Like
//! `count_tokens` they are counted in the caller's request rate and nothing else, and they only
//! show what the caller may see: nothing here carries a deployment's URL or credential.

use std::collections::BTreeSet;
use std::sync::Arc;

use litellm_domain::router::policy::UnsupportedPolicy;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Capabilities, DeploymentView, Protocol, ProviderId, upstream_model_of,
};
use litellm_protocol::utils::{SupportedParams, TokenCounterRequest, TransformRequest};
use litellm_protocol::{Extra, chat, generate_content as gc};
use serde::Serialize;
use serde_json::{Map, Value};

use super::Inbound;
use super::count_tokens::{counted_in_rate, resolve_target};
use super::gemini_native::{self, Countable};
use super::pipeline::deployment_url;
use super::services::PipelineServices;
use crate::admission::AdmissionShape;
use crate::bridge::select_target;
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::router::{RouterError, group_deployments};
use litellm_domain::admission::headers::RateLimitHeaders;

/// The body fields of a token counter request that carry text, in the order they are read.
const COUNTED_FIELDS: [&str; 6] = [
    "system",
    "instructions",
    "messages",
    "prompt",
    "input",
    "tools",
];

fn invalid(reason: &str) -> AppError {
    AppError::InvalidRequest {
        reason: reason.to_owned(),
    }
}

/// What a token counter request counts. A body with `contents` is a Gemini request and goes
/// through the Gemini gate; any other body counts the text fields it carries.
pub(super) fn token_counter_input(req: &TokenCounterRequest) -> Result<Countable, AppError> {
    if req.extra.contains_key("contents") {
        let body: Map<String, Value> = req.extra.clone().into_iter().collect();
        let request: gc::Request = serde_json::from_value(Value::Object(body))
            .map_err(|_| invalid("the request does not match the Gemini schema"))?;
        return gemini_native::request_input(&request)
            .map_err(|reason| AppError::InvalidRequest { reason });
    }
    let text: String = COUNTED_FIELDS
        .iter()
        .filter_map(|field| req.extra.get(*field))
        .map(Value::to_string)
        .collect();
    if text.is_empty() {
        return Err(invalid("the request carries nothing to count"));
    }
    Ok(Countable { text, media: 0 })
}

/// What a request would become on its way to the deployment the gateway would pick, as far as the
/// gateway shapes it. A request that needs a bridge reports the bridge and carries no body: the
/// conversion is not previewed.
#[derive(Debug, Clone, Serialize)]
pub struct TransformPreview {
    pub model: String,
    pub protocol: &'static str,
    pub target_protocol: &'static str,
    pub bridge: Option<&'static str>,
    pub upstream_model: String,
    pub body: Option<chat::Request>,
}

/// A preview or a parameter table, with the rate-limit headers of the caller's scopes.
#[derive(Debug, Clone)]
pub struct Answered<T> {
    pub answer: T,
    pub ratelimit: RateLimitHeaders,
}

pub struct Utils<A: ApiAuthentication> {
    svc: Arc<PipelineServices<A>>,
}

fn protocol_name(protocol: Protocol) -> &'static str {
    match protocol {
        Protocol::Chat => "chat",
        Protocol::Messages => "messages",
        Protocol::Responses => "responses",
        Protocol::TextCompletion => "text_completion",
        Protocol::GenerateContent => "generate_content",
        Protocol::Interactions => "interactions",
        Protocol::A2a => "a2a",
        Protocol::Embeddings => "embeddings",
        Protocol::ImageGeneration => "image_generation",
        Protocol::ImageEdit => "image_edit",
        Protocol::ImageVariation => "image_variation",
        Protocol::Transcription => "transcription",
        Protocol::Translation => "translation",
        Protocol::Speech => "speech",
        Protocol::Moderations => "moderations",
        Protocol::Rerank => "rerank",
        Protocol::Ocr => "ocr",
        Protocol::Decisions => "decisions",
        Protocol::Extraction => "extraction",
        Protocol::AssistantsRuns => "assistants_runs",
    }
}

impl<A: ApiAuthentication + 'static> Utils<A> {
    pub fn new(svc: Arc<PipelineServices<A>>) -> Utils<A> {
        Utils { svc }
    }

    fn capabilities(&self, row: &DeploymentRow, captured: Option<&str>) -> Option<Capabilities> {
        let base = deployment_url(row)?;
        self.svc
            .providers
            .get(&ProviderId(row.provider.clone()))
            .map(|ports| {
                ports.provider().capabilities(&DeploymentView {
                    row,
                    captured_model: captured,
                    base_url: &base,
                    provider_params: &row.params.provider,
                    flags: None,
                })
            })
    }

    /// The parameters every deployment of the group `model` names accepts, and those at least one
    /// accepts.
    pub async fn supported_params(
        &self,
        inbound: &Inbound,
        model: &str,
    ) -> Result<Answered<SupportedParams>, AppError> {
        let svc = &*self.svc;
        let principal = svc
            .auth
            .authenticate_inference(inbound.creds.as_ref(), &inbound.ctx)
            .await?;
        svc.admission
            .gate(&principal, AdmissionShape::COUNT_TOKENS)
            .await?;
        let target = resolve_target(svc, &principal, model)?;
        let captured = target.requested.captured.as_deref();
        let snapshot = svc.snapshot.load();
        let rows = group_deployments(&snapshot, &principal, target.requested.group);
        let (answer, ratelimit) = counted_in_rate(
            svc,
            &principal,
            AdmissionShape::COUNT_TOKENS,
            target.requested.group,
            async {
                let tables: Vec<BTreeSet<String>> = rows
                    .iter()
                    .filter_map(|row| {
                        let caps = self.capabilities(row, captured)?;
                        Some(
                            caps.params
                                .supported
                                .difference(&row.params.params_remove)
                                .cloned()
                                .collect(),
                        )
                    })
                    .collect();
                let first = tables
                    .first()
                    .ok_or(AppError::Routing(RouterError::NoAuthorizedCandidate))?;
                let intersection = tables.iter().skip(1).fold(first.clone(), |all, table| {
                    all.intersection(table).cloned().collect()
                });
                let union = tables.iter().flatten().cloned().collect::<BTreeSet<_>>();
                let rejecting = rows
                    .iter()
                    .any(|row| row.params.unsupported_params == UnsupportedPolicy::Reject);
                Ok(SupportedParams {
                    model: model.to_owned(),
                    intersection: intersection.into_iter().collect(),
                    union: union.into_iter().collect(),
                    unsupported_params: if rejecting { "reject" } else { "drop" }.to_owned(),
                    extra: Extra::new(),
                })
            },
        )
        .await?;
        Ok(Answered { answer, ratelimit })
    }

    /// Previews the chat request `inbound` carries for the deployment the gateway would pick
    /// first: the model it would send, and the bridge it would need.
    pub async fn transform_request(
        &self,
        inbound: &Inbound,
    ) -> Result<Answered<TransformPreview>, AppError> {
        let svc = &*self.svc;
        let principal = svc
            .auth
            .authenticate_inference(inbound.creds.as_ref(), &inbound.ctx)
            .await?;
        svc.admission
            .gate(&principal, AdmissionShape::COUNT_TOKENS)
            .await?;
        let mut body: Value = serde_json::from_slice(&inbound.body)
            .map_err(|_| invalid("the request body is not valid JSON"))?;
        body.as_object_mut()
            .ok_or_else(|| invalid("the request body must be a JSON object"))?
            .remove("litellm");
        let named: TransformRequest = serde_json::from_value(body.clone())
            .map_err(|_| invalid("the request must name a model"))?;
        let mut request: chat::Request = serde_json::from_value(body)
            .map_err(|_| invalid("the request is not a chat completions request"))?;
        let target = resolve_target(svc, &principal, &named.model)?;
        let captured = target.requested.captured.as_deref();
        let snapshot = svc.snapshot.load();
        let rows = group_deployments(&snapshot, &principal, target.requested.group);
        let (answer, ratelimit) = counted_in_rate(
            svc,
            &principal,
            AdmissionShape::COUNT_TOKENS,
            target.requested.group,
            async {
                let (row, caps) = rows
                    .iter()
                    .find_map(|row| Some((row, self.capabilities(row, captured)?)))
                    .ok_or(AppError::Routing(RouterError::NoAuthorizedCandidate))?;
                let (protocol, bridge) = select_target(Protocol::Chat, caps.native)
                    .ok_or(AppError::Routing(RouterError::NoAuthorizedCandidate))?;
                let upstream_model = upstream_model_of(row, captured).into_owned();
                request.model.clone_from(&upstream_model);
                Ok(TransformPreview {
                    model: named.model.clone(),
                    protocol: protocol_name(Protocol::Chat),
                    target_protocol: protocol_name(protocol),
                    bridge: bridge.map(|bridge| bridge.name()),
                    upstream_model,
                    body: bridge.is_none().then_some(request),
                })
            },
        )
        .await?;
        Ok(Answered { answer, ratelimit })
    }
}
