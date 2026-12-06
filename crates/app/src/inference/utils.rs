//! The gateway's own `/v1/utils/*` tool endpoints (design §8.2, appendix A.4.1): the request
//! preview and the parameter support of a model group, the input of the token counter, the token
//! ids of a text and back, and the cost of a usage. Like `count_tokens` they are counted in the
//! caller's request rate and nothing else, and they only show what the caller may see: nothing
//! here carries a deployment's URL or credential.

use std::collections::BTreeSet;
use std::sync::Arc;

use litellm_domain::controls::ControlError;
use litellm_domain::controls::rules::{Capability, ControlRule};
use litellm_domain::cost::apply::{CostLine, apply};
use litellm_domain::cost::meter::Meter;
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::money::Money;
use litellm_domain::router::policy::UnsupportedPolicy;
use litellm_domain::usage::Usage;
use litellm_domain::usage::normalize::{AnthropicUsage, OpenAiChatUsage, OpenAiResponsesUsage};
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Capabilities, DeploymentView, Protocol, ProviderId, upstream_model_of,
};
use litellm_ports::tokenizer::{Tokenizer, TokenizerError};
use litellm_protocol::utils::{SupportedParams, TokenCounterRequest, TransformRequest};
use litellm_protocol::{Extra, chat, generate_content as gc};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::count_tokens::{Target, counted_in_rate, resolve_target};
use super::gemini_native::{self, Countable};
use super::pipeline::{deployment_url, price_version};
use super::services::PipelineServices;
use super::{Inbound, OwnedPricing};
use crate::admission::AdmissionShape;
use crate::auth::Principal;
use crate::bridge::{Bridge, BridgeCx, LossyReport, ModelCaps, b1, b2, select_target};
use crate::catalog::lookup;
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
/// gateway shapes it: the chat request with the upstream model, or, for a deployment that serves
/// only messages or responses, the request the bridge makes of it and the fields that crossed the
/// bridge with loss (`lossy`) or were dropped (`dropped`). The preview names no deployment URL and
/// carries no credential: nothing it is built from holds one.
#[derive(Debug, Clone, Serialize)]
pub struct TransformPreview {
    pub model: String,
    pub protocol: &'static str,
    pub target_protocol: &'static str,
    pub bridge: Option<&'static str>,
    pub upstream_model: String,
    pub body: Value,
    pub lossy: Vec<String>,
    pub dropped: Vec<String>,
}

/// `POST /v1/utils/tokenize` (A.4.1 `encode`).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct TokenizeBody {
    model: String,
    text: String,
}

/// `POST /v1/utils/detokenize` (A.4.1 `decode`).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct DetokenizeBody {
    model: String,
    tokens: Vec<u32>,
}

/// The token ids of a text under the public tokenizer of the deployment the gateway would pick.
#[derive(Debug, Clone, Serialize)]
pub struct Tokenized {
    pub model: String,
    pub tokenizer: &'static str,
    pub tokens: Vec<u32>,
    pub count: usize,
}

/// The text token ids decode to under the same tokenizer as [`Tokenized`].
#[derive(Debug, Clone, Serialize)]
pub struct Detokenized {
    pub model: String,
    pub tokenizer: &'static str,
    pub text: String,
}

/// What `usage` costs under the catalog price of the deployment the gateway would pick and the
/// active price version (A.4.1 `completion_cost`). A meter the catalog does not price is listed
/// in `price_missing` and adds nothing to `cost`; it is never priced at zero.
#[derive(Debug, Clone, Serialize)]
pub struct Costed {
    pub model: String,
    pub cost: Money,
    pub lines: Vec<CostLine>,
    pub price_missing: BTreeSet<Meter>,
    pub price_version: PriceVersion,
}

/// The usage a cost request carries: `usage` of the body (a bare `{model, usage}` or a whole
/// response), in the chat shape (`prompt_tokens`), the Responses shape (`object: "response"`) or
/// the Messages shape (`input_tokens`).
fn usage_of(body: &Map<String, Value>) -> Result<Usage, AppError> {
    let usage = body
        .get("usage")
        .filter(|usage| usage.is_object())
        .ok_or_else(|| invalid("the request must carry a `usage` object"))?;
    let tier = body.get("service_tier").and_then(Value::as_str);
    let unreadable = |_| invalid("the `usage` object is not a usage this gateway reads");
    let normalized = if usage.get("prompt_tokens").is_some() {
        serde_json::from_value::<OpenAiChatUsage>(usage.clone())
            .map_err(unreadable)?
            .normalize(tier)
    } else if body.get("object").and_then(Value::as_str) == Some("response") {
        serde_json::from_value::<OpenAiResponsesUsage>(usage.clone())
            .map_err(unreadable)?
            .normalize(tier)
    } else if usage.get("input_tokens").is_some() {
        serde_json::from_value::<AnthropicUsage>(usage.clone())
            .map_err(unreadable)?
            .normalize()
    } else {
        return Err(invalid(
            "the `usage` object names neither prompt_tokens nor input_tokens",
        ));
    };
    normalized.map_err(|error| AppError::InvalidRequest {
        reason: format!("usage: {error}"),
    })
}

fn tokenizer_refusal(error: TokenizerError) -> AppError {
    match error {
        TokenizerError::UnknownToken(id) => AppError::InvalidRequest {
            reason: format!("token id {id} is not in the model's tokenizer"),
        },
        TokenizerError::Unsupported => {
            invalid("the model's tokenizer does not expose token ids")
        }
        TokenizerError::Encode(_) => invalid("the text could not be tokenized"),
    }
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

fn to_json<T: Serialize>(request: &T) -> Result<Value, AppError> {
    serde_json::to_value(request)
        .map_err(|_| AppError::Internal("a preview could not be serialized"))
}

/// The request chat `request` becomes on the bridge to the deployment's native protocol, by the
/// request direction of the bridge the pipeline itself converts with.
fn bridged_body(
    bridge: Bridge,
    request: &chat::Request,
    cx: &BridgeCx<'_>,
) -> Result<(Value, LossyReport), AppError> {
    match bridge {
        Bridge::B1 => {
            let (converted, report) = b1::request(request, cx)?;
            Ok((to_json(&converted)?, report))
        }
        Bridge::B2 => {
            let (converted, report) = b2::request(request, cx)?;
            Ok((to_json(&converted)?, report))
        }
        _ => Err(AppError::Internal(
            "a chat request has no other bridge to preview",
        )),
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

    /// The caller of a utility call, admitted to the gate of `count_tokens` (rpm only).
    async fn caller(&self, inbound: &Inbound) -> Result<Arc<Principal>, AppError> {
        let svc = &*self.svc;
        let principal = svc
            .auth
            .authenticate_inference(inbound.creds.as_ref(), &inbound.ctx)
            .await?;
        svc.admission
            .gate(&principal, AdmissionShape::COUNT_TOKENS)
            .await?;
        Ok(principal)
    }

    /// The public tokenizer of the first deployment of the group `model` names that declares one.
    /// A group whose deployments name none (a provider-private tokenizer) is refused with 400: an
    /// estimate tokenizer would give ids the model never sees.
    fn public_tokenizer(
        &self,
        principal: &Principal,
        target: &Target,
    ) -> Result<(&'static str, Arc<dyn Tokenizer>), AppError> {
        let snapshot = self.svc.snapshot.load();
        let captured = target.requested.captured.as_deref();
        let name = group_deployments(&snapshot, principal, target.requested.group)
            .iter()
            .find_map(|row| self.capabilities(row, captured)?.tokenizer)
            .ok_or_else(|| invalid("the model has no public tokenizer"))?;
        let tokenizer = self
            .svc
            .tokenizers
            .get(name)
            .ok_or(AppError::Internal("the model's tokenizer is not loaded"))?;
        Ok((name, Arc::clone(tokenizer)))
    }

    /// The token ids `text` encodes to (`POST /v1/utils/tokenize`).
    pub async fn tokenize(&self, inbound: &Inbound) -> Result<Answered<Tokenized>, AppError> {
        let principal = self.caller(inbound).await?;
        let body: TokenizeBody = serde_json::from_slice(&inbound.body)
            .map_err(|_| invalid("the request must be {\"model\", \"text\"}"))?;
        let svc = &*self.svc;
        let target = resolve_target(svc, &principal, &body.model)?;
        let (name, tokenizer) = self.public_tokenizer(&principal, &target)?;
        let (answer, ratelimit) = counted_in_rate(
            svc,
            &principal,
            AdmissionShape::COUNT_TOKENS,
            target.requested.group,
            async {
                let text = body.text.clone();
                let tokens = tokio::task::spawn_blocking(move || tokenizer.encode(&text))
                    .await
                    .map_err(|_| AppError::Internal("the tokenizer task failed"))?
                    .map_err(tokenizer_refusal)?;
                Ok(Tokenized {
                    model: body.model.clone(),
                    tokenizer: name,
                    count: tokens.len(),
                    tokens,
                })
            },
        )
        .await?;
        Ok(Answered { answer, ratelimit })
    }

    /// The text token ids decode to (`POST /v1/utils/detokenize`); an id the tokenizer does not
    /// define is refused with 400.
    pub async fn detokenize(&self, inbound: &Inbound) -> Result<Answered<Detokenized>, AppError> {
        let principal = self.caller(inbound).await?;
        let body: DetokenizeBody = serde_json::from_slice(&inbound.body)
            .map_err(|_| invalid("the request must be {\"model\", \"tokens\"}"))?;
        let svc = &*self.svc;
        let target = resolve_target(svc, &principal, &body.model)?;
        let (name, tokenizer) = self.public_tokenizer(&principal, &target)?;
        let (answer, ratelimit) = counted_in_rate(
            svc,
            &principal,
            AdmissionShape::COUNT_TOKENS,
            target.requested.group,
            async {
                let ids = body.tokens.clone();
                let text = tokio::task::spawn_blocking(move || tokenizer.decode(&ids))
                    .await
                    .map_err(|_| AppError::Internal("the tokenizer task failed"))?
                    .map_err(tokenizer_refusal)?;
                Ok(Detokenized {
                    model: body.model.clone(),
                    tokenizer: name,
                    text,
                })
            },
        )
        .await?;
        Ok(Answered { answer, ratelimit })
    }

    /// What the usage of the body costs (`POST /v1/utils/cost`): the catalog entry of the first
    /// deployment of the group the caller may use, adjusted as of now, under the active price
    /// version. It computes; it bills nothing and is not the authority for a past request's cost.
    pub async fn cost(&self, inbound: &Inbound) -> Result<Answered<Costed>, AppError> {
        let principal = self.caller(inbound).await?;
        let body: Map<String, Value> = serde_json::from_slice(&inbound.body)
            .map_err(|_| invalid("the request body must be a JSON object"))?;
        let model = body
            .get("model")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid("the request must name a model"))?
            .to_owned();
        let usage = usage_of(&body)?;
        let svc = &*self.svc;
        let target = resolve_target(svc, &principal, &model)?;
        let snapshot = svc.snapshot.load();
        let price = price_version(&snapshot)?;
        let captured = target.requested.captured.as_deref();
        let (answer, ratelimit) = counted_in_rate(
            svc,
            &principal,
            AdmissionShape::COUNT_TOKENS,
            target.requested.group,
            async {
                let rows = group_deployments(&snapshot, &principal, target.requested.group);
                let row = rows
                    .first()
                    .ok_or(AppError::Routing(RouterError::NoAuthorizedCandidate))?;
                let now = svc.clock.now();
                let entry =
                    snapshot.priced_entry(row, &upstream_model_of(row, captured), now);
                let pricing = OwnedPricing::new(entry.as_ref(), now, price);
                let view = pricing.view();
                let breakdown = apply(view.prices, view.adjustments, &usage, &view.ctx)
                    .map_err(|error| AppError::InvalidRequest {
                        reason: format!("usage: {error}"),
                    })?;
                Ok(Costed {
                    model: model.clone(),
                    cost: breakdown.total,
                    lines: breakdown.lines,
                    price_missing: breakdown.price_missing,
                    price_version: breakdown.price_version,
                })
            },
        )
        .await?;
        Ok(Answered { answer, ratelimit })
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
    /// first: the request it would send (through the bridge the deployment needs, if any) and what
    /// the bridge loses. Only a caller that holds `transform_debug` may ask: the answer shows how the
    /// gateway shapes a request for an upstream.
    pub async fn transform_request(
        &self,
        inbound: &Inbound,
    ) -> Result<Answered<TransformPreview>, AppError> {
        let svc = &*self.svc;
        let principal = svc
            .auth
            .authenticate_inference(inbound.creds.as_ref(), &inbound.ctx)
            .await?;
        if !svc
            .capabilities
            .capabilities(&principal)
            .contains(&Capability::TransformDebug)
        {
            return Err(AppError::Control(ControlError::NotPermitted {
                name: "transform_request".to_owned(),
                rule: ControlRule::Capability(Capability::TransformDebug),
            }));
        }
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
                let (body, report) = match bridge {
                    None => (to_json(&request)?, LossyReport::default()),
                    Some(bridge) => {
                        let entry = snapshot
                            .catalog_for(row.owner_org)
                            .and_then(|catalog| lookup(catalog, &row.provider, &upstream_model));
                        let cx = BridgeCx {
                            target_model: &upstream_model,
                            target_model_caps: entry.map_or_else(Default::default, |entry| {
                                ModelCaps::of_catalog(&entry.capabilities)
                            }),
                            same_provider_family: false,
                            unsupported: row.params.unsupported_params,
                            catalog_max_output: entry
                                .and_then(|entry| entry.capabilities.max_output_tokens),
                            effort_table: &svc.effort,
                        };
                        bridged_body(bridge, &request, &cx)?
                    }
                };
                Ok(TransformPreview {
                    model: named.model.clone(),
                    protocol: protocol_name(Protocol::Chat),
                    target_protocol: protocol_name(protocol),
                    bridge: bridge.map(|bridge| bridge.name()),
                    upstream_model,
                    body,
                    lossy: report.lossy().map(str::to_owned).collect(),
                    dropped: report.dropped().map(str::to_owned).collect(),
                })
            },
        )
        .await?;
        Ok(Answered { answer, ratelimit })
    }
}
