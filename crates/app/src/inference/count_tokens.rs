//! `POST /v1/messages/count_tokens` (design §7.2, §8.2): the input tokens of a Messages request.
//! The caller is authenticated, held to the model permissions of its keys and teams and counted
//! against its request-rate limits like any call, but the count is not billed: no operation is
//! created and no token or concurrency limit applies. A deployment whose adapter counts
//! natively is asked once, without retry or fallback; for any other the gateway counts with the
//! public tokenizer the deployment names, and the answer is marked as an estimate.

use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant};

use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::admission::models::Resolution;
use litellm_domain::controls::RequestControls;
use litellm_domain::ratelimit::InputTokens;
use litellm_ports::config::{DeploymentRow, GroupSettings, ModelGroupRow};
use litellm_domain::router::policy::UnsupportedPolicy;
use litellm_ports::provider::{Call, DeploymentView, Protocol, ProviderId, upstream_model_of};
use litellm_ports::telemetry::{
    RequestLabels, RequestOutcome, StatusClass, Surface, TokenDirections,
};
use litellm_protocol::generate_content as gc;
use litellm_protocol::messages::{CountTokensRequest, CountTokensResponse};
use litellm_protocol::responses::InputTokensRequest;
use litellm_protocol::utils::TokenCounterRequest;
use rust_decimal::Decimal;
use serde_json::Value;

use super::Inbound;
use super::controls::call_policy;
use super::gemini_native::{self, Countable, MEDIA_PART_TOKENS};
use super::media_gate::{pointer_free, unique_keys};
use super::pipeline::{check_wildcard, deployment_url, tenant_dims};
use super::services::PipelineServices;
use super::settle::settle_with_retries;
use super::utils::token_counter_input;
use crate::admission::{AdmissionShape, CallPlan};
use crate::auth::{Principal, resolve_requested_model};
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::responses::expand::{expand_history, find_parent, input_items, viewer_of};
use crate::router::{RouterError, group_deployments, group_row};
use litellm_domain::admission::headers::RateLimitHeaders;
use litellm_domain::admission::models::ResolvedModel;
use litellm_domain::ids::ModelGroupId;

/// A counted request: the answer, whether the gateway estimated it, and the rate-limit headers of
/// the caller's scopes.
#[derive(Debug, Clone)]
pub struct Counted {
    pub response: CountTokensResponse,
    /// The gateway counted with a public tokenizer (`x-litellm-token-count: estimated`).
    pub estimated: bool,
    /// The tokenizer that counted; `None` for an upstream's own count.
    pub tokenizer: Option<&'static str>,
    pub ratelimit: RateLimitHeaders,
}

/// The answer of a count before it carries the rate-limit headers.
struct Answer {
    response: CountTokensResponse,
    estimated: bool,
    tokenizer: Option<&'static str>,
}

pub struct CountTokens<A: ApiAuthentication> {
    svc: Arc<PipelineServices<A>>,
}

fn invalid(reason: &str) -> AppError {
    AppError::InvalidRequest {
        reason: reason.to_owned(),
    }
}

/// Which endpoint a count serves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Messages,
    ResponsesInput,
    Gemini,
    TokenCounter,
}

/// The request a count reads.
enum Subject {
    Messages(CountTokensRequest),
    Input(InputTokensRequest),
    Gemini { model: String, input: Countable },
    TokenCounter { model: String, input: Countable },
}

fn token_counter_subject(body: &[u8]) -> Result<Subject, AppError> {
    let request: TokenCounterRequest = parse(body)?;
    let input = token_counter_input(&request)?;
    Ok(Subject::TokenCounter {
        model: request.model,
        input,
    })
}

/// The count request of a Gemini `countTokens` call. The edge puts the model of the path into the
/// body; the gate refuses the request before any group is resolved.
fn gemini_subject(body: &[u8]) -> Result<Subject, AppError> {
    let mut value: Value =
        serde_json::from_slice(body).map_err(|_| invalid("the request body is not valid JSON"))?;
    let object = value
        .as_object_mut()
        .ok_or_else(|| invalid("the request body must be a JSON object"))?;
    let Some(Value::String(model)) = object.remove("model") else {
        return Err(invalid("the request must name a model"));
    };
    object.remove("litellm");
    let request: gc::CountTokensRequest = serde_json::from_value(value)
        .map_err(|_| invalid("the request does not match the endpoint's schema"))?;
    let input = gemini_native::count_input(&request)
        .map_err(|reason| AppError::InvalidRequest { reason })?;
    Ok(Subject::Gemini { model, input })
}

/// The request as the client sent it, without the `litellm` object a count does not take.
fn parse<T: serde::de::DeserializeOwned>(body: &[u8]) -> Result<T, AppError> {
    let mut value: Value =
        serde_json::from_slice(body).map_err(|_| invalid("the request body is not valid JSON"))?;
    value
        .as_object_mut()
        .ok_or_else(|| invalid("the request body must be a JSON object"))?
        .remove("litellm");
    serde_json::from_value(value)
        .map_err(|_| invalid("the request does not match the endpoint's schema"))
}

impl Subject {
    fn parse(kind: Kind, body: &[u8]) -> Result<Subject, AppError> {
        if matches!(kind, Kind::Messages | Kind::Gemini | Kind::TokenCounter) {
            unique_keys(body).map_err(|reason| AppError::InvalidRequest { reason })?;
        }
        match kind {
            Kind::Messages => messages_subject(body),
            Kind::ResponsesInput => parse(body).map(Subject::Input),
            Kind::Gemini => gemini_subject(body),
            Kind::TokenCounter => token_counter_subject(body),
        }
    }

    /// The model the count is served by; a Responses count that names none cannot pick a group.
    fn model(&self) -> Result<&str, AppError> {
        match self {
            Subject::Messages(req) => Ok(&req.model),
            Subject::Gemini { model, .. } | Subject::TokenCounter { model, .. } => Ok(model),
            Subject::Input(req) => req
                .model
                .as_deref()
                .ok_or_else(|| invalid("the request must name a model")),
        }
    }

    /// The text a count reads. Messages: the system prompt, the messages and the tool
    /// definitions. Responses: the instructions, the history of `previous_response_id`, the input
    /// and the tool definitions. Gemini and the token counter: what their gate already read.
    async fn text<A: ApiAuthentication + 'static>(
        &self,
        svc: &PipelineServices<A>,
        principal: &Principal,
    ) -> Result<Countable, AppError> {
        match self {
            Subject::Gemini { input, .. } | Subject::TokenCounter { input, .. } => {
                Ok(input.clone())
            }
            Subject::Messages(req) => {
                let system = req.system.as_ref().map_or("", |system| system.get());
                let messages = serde_json::to_string(&req.messages).unwrap_or_default();
                let tools = req
                    .tools
                    .as_ref()
                    .and_then(|tools| serde_json::to_string(tools).ok())
                    .unwrap_or_default();
                Ok(Countable {
                    text: format!("{system}{messages}{tools}"),
                    media: 0,
                })
            }
            Subject::Input(req) => {
                let store = &*svc.responses.store;
                let history = match &req.previous_response_id {
                    None => Vec::new(),
                    Some(raw) => {
                        let viewer = viewer_of(principal);
                        let parent = find_parent(store, &viewer, raw, svc.clock.now()).await?;
                        expand_history(store, &parent, Vec::new()).await?
                    }
                };
                let input = input_items(req.input.clone())?;
                serde_json::to_string(&(&req.instructions, &history, &input, &req.tools))
                    .map(|text| Countable { text, media: 0 })
                    .map_err(|_| AppError::Internal("the count input cannot be encoded"))
            }
        }
    }
}

/// The model group a request that names a model is served by, for a caller that may use it.
pub(super) struct Target {
    pub(super) requested: ResolvedModel,
    pub(super) row: ModelGroupRow,
    pub(super) settings: GroupSettings,
}

/// Resolves `model` for `principal`: a group the caller may not use does not exist for it.
pub(super) fn resolve_target<A: ApiAuthentication + 'static>(
    svc: &PipelineServices<A>,
    principal: &Principal,
    model: &str,
) -> Result<Target, AppError> {
    let snapshot = svc.snapshot.load();
    let requested = match resolve_requested_model(&snapshot, principal, model) {
        Resolution::Resolved(resolved) => resolved,
        Resolution::Unavailable(group) => return Err(AppError::ModelUnavailable { group }),
        Resolution::NotFound => return Err(AppError::ModelNotFound),
    };
    let row = group_row(&snapshot, principal, requested.group).ok_or(AppError::ModelNotFound)?;
    let settings = row
        .settings
        .as_ref()
        .ok_or(AppError::ModelUnavailable { group: row.id })?;
    check_wildcard(&snapshot, principal, row, &requested)?;
    Ok(Target {
        requested,
        row: row.clone(),
        settings: settings.clone(),
    })
}

/// Counts one request in the request rate of `principal` and bills nothing: the work runs between
/// the admission and the settlement of a ticket that reserves no token, permit or operation.
pub(crate) async fn counted_in_rate<A, T>(
    svc: &PipelineServices<A>,
    principal: &Principal,
    shape: AdmissionShape,
    group: ModelGroupId,
    work: impl Future<Output = Result<T, AppError>>,
) -> Result<(T, RateLimitHeaders), AppError>
where
    A: ApiAuthentication + 'static,
{
    counted_under(svc, principal, shape, plan(group), work).await
}

/// [`counted_in_rate`] for a plan that carries a token estimate: the limits of `shape` that count
/// tokens count it too.
pub(crate) async fn counted_under<A, T>(
    svc: &PipelineServices<A>,
    principal: &Principal,
    shape: AdmissionShape,
    plan: CallPlan,
    work: impl Future<Output = Result<T, AppError>>,
) -> Result<(T, RateLimitHeaders), AppError>
where
    A: ApiAuthentication + 'static,
{
    let ticket = svc.admission.admit(principal, shape, plan).await?;
    let ratelimit = ticket.headers().clone();
    let outcome = work.await;
    if let Err(error) = settle_with_retries(
        &*svc.admission,
        svc.cfg.settle_retries,
        ticket,
        Vec::new(),
        0,
    )
    .await
    {
        tracing::error!(event = "count_tokens_settlement_failed", %error);
    }
    outcome.map(|value| (value, ratelimit))
}

impl<A: ApiAuthentication + 'static> CountTokens<A> {
    pub fn new(svc: Arc<PipelineServices<A>>) -> CountTokens<A> {
        CountTokens { svc }
    }

    /// Counts the input tokens of the Messages request `inbound` carries.
    pub async fn run(&self, inbound: Inbound) -> Result<Counted, AppError> {
        self.measured(inbound, Kind::Messages).await
    }

    /// Counts the input tokens of the Responses request `inbound` carries
    /// (`POST /v1/responses/input_tokens`, design §8.18.3): rpm only, always an estimate.
    pub async fn run_input(&self, inbound: Inbound) -> Result<Counted, AppError> {
        self.measured(inbound, Kind::ResponsesInput).await
    }

    /// Counts the input tokens of the Gemini `countTokens` request `inbound` carries; the model of
    /// the path is in the body. Always an estimate.
    pub async fn run_gemini(&self, inbound: Inbound) -> Result<Counted, AppError> {
        self.measured(inbound, Kind::Gemini).await
    }

    /// Counts the request any protocol's body `inbound` carries (`POST /v1/utils/token_counter`).
    pub async fn run_token_counter(&self, inbound: Inbound) -> Result<Counted, AppError> {
        self.measured(inbound, Kind::TokenCounter).await
    }

    async fn measured(&self, inbound: Inbound, kind: Kind) -> Result<Counted, AppError> {
        let started = Instant::now();
        let mut labels = None;
        let result = self.counted(&inbound, kind, &mut labels).await;
        if let Some(labels) = labels {
            self.record(&labels, &result, started);
        }
        result
    }

    fn record(&self, labels: &RequestLabels, result: &Result<Counted, AppError>, started: Instant) {
        let status_class = match result {
            Ok(_) => StatusClass::Success,
            Err(error) if error.is_client_fault() => StatusClass::ClientError,
            Err(_) => StatusClass::ServerError,
        };
        let e2e = started.elapsed();
        self.svc.metrics.request(
            labels,
            &RequestOutcome {
                status_class,
                e2e,
                upstream: None,
                ttft: None,
                overhead: e2e,
                tokens_in: result
                    .as_ref()
                    .map_or(0, |counted| counted.response.input_tokens),
                tokens_out: 0,
                cost: Decimal::ZERO,
                extra_tokens: TokenDirections::default(),
            },
        );
    }

    async fn counted(
        &self,
        inbound: &Inbound,
        kind: Kind,
        labels: &mut Option<RequestLabels>,
    ) -> Result<Counted, AppError> {
        let svc = &*self.svc;
        let principal = svc
            .auth
            .authenticate_inference(inbound.creds.as_ref(), &inbound.ctx)
            .await?;
        svc.admission
            .gate(&principal, AdmissionShape::COUNT_TOKENS)
            .await?;
        let subject = Subject::parse(kind, &inbound.body)?;
        let Target {
            requested,
            row,
            settings,
        } = resolve_target(svc, &principal, subject.model()?)?;
        *labels = Some(RequestLabels {
            org: row.owner_org,
            model_group: row.name,
            provider: "none".to_owned(),
            surface: Surface::CountTokens,
            tenant: tenant_dims(&principal, &[]),
        });
        let (answer, ratelimit) = counted_in_rate(
            svc,
            &principal,
            AdmissionShape::COUNT_TOKENS,
            requested.group,
            self.count(inbound, &principal, &requested, &settings, &subject),
        )
        .await?;
        Ok(Counted {
            response: answer.response,
            estimated: answer.estimated,
            tokenizer: answer.tokenizer,
            ratelimit,
        })
    }

    async fn count(
        &self,
        inbound: &Inbound,
        principal: &Principal,
        requested: &ResolvedModel,
        settings: &GroupSettings,
        subject: &Subject,
    ) -> Result<Answer, AppError> {
        let snapshot = self.svc.snapshot.load();
        let rows = group_deployments(&snapshot, principal, requested.group);
        let captured = requested.captured.as_deref();
        if let Subject::Messages(req) = subject
            && let Some(native) = rows.iter().find(|row| self.counts_natively(row, captured))
        {
            let response = self
                .ask(inbound, native, captured, settings, req.clone())
                .await?;
            return Ok(Answer {
                response,
                estimated: false,
                tokenizer: None,
            });
        }
        let first = rows
            .first()
            .ok_or(AppError::Routing(RouterError::NoAuthorizedCandidate))?;
        let input = subject.text(&*self.svc, principal).await?;
        let (counted, tokenizer) = self.estimate(first, captured, input.text).await;
        let media = input.media.saturating_mul(MEDIA_PART_TOKENS);
        Ok(Answer {
            response: CountTokensResponse {
                input_tokens: counted.saturating_add(media),
                extra: litellm_protocol::Extra::new(),
            },
            estimated: true,
            tokenizer: Some(tokenizer),
        })
    }

    fn counts_natively(&self, row: &DeploymentRow, captured: Option<&str>) -> bool {
        let Some(base) = deployment_url(row) else {
            return false;
        };
        self.svc
            .providers
            .get(&ProviderId(row.provider.clone()))
            .is_some_and(|ports| {
                ports.count_tokens.is_some()
                    && ports
                        .provider()
                        .capabilities(&DeploymentView {
                            row,
                            captured_model: captured,
                            base_url: &base,
                            provider_params: &row.params.provider,
                            flags: None,
                        })
                        .count_tokens_native
            })
    }

    async fn ask(
        &self,
        inbound: &Inbound,
        row: &DeploymentRow,
        captured: Option<&str>,
        settings: &GroupSettings,
        request: CountTokensRequest,
    ) -> Result<CountTokensResponse, AppError> {
        let svc = &*self.svc;
        let base =
            deployment_url(row).ok_or(AppError::Internal("the deployment has no usable url"))?;
        let ports = svc
            .providers
            .get(&ProviderId(row.provider.clone()))
            .ok_or(AppError::Internal("the deployment cannot count tokens"))?;
        let port = ports
            .count_tokens
            .as_ref()
            .ok_or(AppError::Internal("the deployment cannot count tokens"))?;
        let view = DeploymentView {
            row,
            captured_model: captured,
            base_url: &base,
            provider_params: &row.params.provider,
            flags: None,
        };
        // The count goes to the upstream as a Messages body: it takes the keys a Messages call
        // takes there and no other (user ruling 122).
        let accepted = ports.provider().accepted_extra(Protocol::Messages, &view);
        super::extra_gate::screen(
            &super::extra_gate::count_tokens_keys(&request),
            &accepted,
            UnsupportedPolicy::Reject,
        )?;
        let credentials = svc.credentials.resolve(row, None).await?;
        let policy = call_policy(settings, &RequestControls::default());
        let span =
            tracing::info_span!("provider.count_tokens", model = %upstream_model_of(row, captured));
        port.count_tokens(Call {
            request,
            deployment: &view,
            credentials: &credentials,
            timeouts: policy.timeouts,
            request_budget: Instant::now() + Duration::from_millis(policy.budget_ms),
            cancel: inbound.cancel.clone(),
            span: &span,
            attempt_index: 0,
            session_id: None,
            client_headers: inbound.client_headers(),
        })
        .await
        .map_err(AppError::Upstream)
    }

    /// The tokens of `text` under the tokenizer the deployment names, else the gateway's
    /// estimate tokenizer; its byte length when none is built in. The name of what counted comes
    /// with the count.
    async fn estimate(
        &self,
        row: &DeploymentRow,
        captured: Option<&str>,
        text: String,
    ) -> (u64, &'static str) {
        let named = deployment_url(row).and_then(|base| {
            self.svc
                .providers
                .get(&ProviderId(row.provider.clone()))
                .and_then(|ports| {
                    ports
                        .provider()
                        .capabilities(&DeploymentView {
                            row,
                            captured_model: captured,
                            base_url: &base,
                            provider_params: &row.params.provider,
                            flags: None,
                        })
                        .tokenizer
                })
        });
        let name = named.unwrap_or(self.svc.cfg.estimate_tokenizer);
        let fallback = u64::try_from(text.len()).unwrap_or(u64::MAX);
        let Some(tokenizer) = self.svc.tokenizers.get(name) else {
            return (fallback, BYTE_LENGTH);
        };
        let tokenizer = Arc::clone(tokenizer);
        match tokio::task::spawn_blocking(move || tokenizer.count(&text)).await {
            Ok(Ok(count)) => (count, name),
            _ => (fallback, BYTE_LENGTH),
        }
    }
}

/// The name reported when no tokenizer counted and the byte length stands in.
const BYTE_LENGTH: &str = "byte_length";

/// The Messages count request, held to the shared media gate over every field it carries.
fn messages_subject(body: &[u8]) -> Result<Subject, AppError> {
    let request: CountTokensRequest = parse(body)?;
    let whole =
        serde_json::to_value(&request).map_err(|_| invalid("the request cannot be read"))?;
    pointer_free(&whole).map_err(|reason| AppError::InvalidRequest { reason })?;
    Ok(Subject::Messages(request))
}

/// The plan of a count: the served group and nothing to reserve.
pub(crate) fn plan(group: ModelGroupId) -> CallPlan {
    CallPlan {
        admit_effects: Vec::new(),
        served_group: group,
        deployment: None,
        provider: None,
        captured_model: None,
        tags: Vec::new(),
        requested_class: None,
        end_user: RequestIdentities {
            header: None,
            body_user: None,
            anthropic_user_id: None,
            safety_identifier: None,
        },
        input: InputTokens {
            uncached: 0,
            cache_read: 0,
        },
        max_output: 0,
        unboundable: None,
        n: 1,
        ops: Vec::new(),
    }
}
