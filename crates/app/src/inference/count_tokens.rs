//! `POST /v1/messages/count_tokens` (design §7.2, §8.2): the input tokens of a Messages request.
//! The caller is authenticated, held to the model permissions of its keys and teams and counted
//! against its request-rate limits like any call, but the count is not billed: no operation is
//! created and no token or concurrency limit applies. A deployment whose adapter counts
//! natively is asked once, without retry or fallback; for any other the gateway counts with the
//! public tokenizer the deployment names, and the answer is marked as an estimate.

use std::sync::Arc;
use std::time::{Duration, Instant};

use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::admission::models::Resolution;
use litellm_domain::controls::RequestControls;
use litellm_domain::ratelimit::InputTokens;
use litellm_ports::config::{DeploymentRow, GroupSettings};
use litellm_ports::provider::{Call, DeploymentView, ProviderId, upstream_model_of};
use litellm_ports::telemetry::{
    RequestLabels, RequestOutcome, StatusClass, Surface, TokenDirections,
};
use litellm_protocol::messages::{CountTokensRequest, CountTokensResponse};
use rust_decimal::Decimal;
use serde_json::Value;

use super::Inbound;
use super::controls::call_policy;
use super::pipeline::{check_wildcard, deployment_url, tenant_dims};
use super::services::PipelineServices;
use super::settle::settle_with_retries;
use crate::admission::{AdmissionShape, CallPlan};
use crate::auth::{Principal, resolve_requested_model};
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::router::{RouterError, group_deployments, group_row};
use litellm_domain::admission::headers::RateLimitHeaders;
use litellm_domain::admission::models::ResolvedModel;

/// A counted request: the answer, whether the gateway estimated it, and the rate-limit headers of
/// the caller's scopes.
#[derive(Debug, Clone)]
pub struct Counted {
    pub response: CountTokensResponse,
    /// The gateway counted with a public tokenizer (`x-litellm-token-count: estimated`).
    pub estimated: bool,
    pub ratelimit: RateLimitHeaders,
}

pub struct CountTokens<A: ApiAuthentication> {
    svc: Arc<PipelineServices<A>>,
}

fn invalid(reason: &str) -> AppError {
    AppError::InvalidRequest {
        reason: reason.to_owned(),
    }
}

/// The request as the client sent it, without the `litellm` object a count does not take.
fn parse(body: &[u8]) -> Result<CountTokensRequest, AppError> {
    let mut value: Value =
        serde_json::from_slice(body).map_err(|_| invalid("the request body is not valid JSON"))?;
    value
        .as_object_mut()
        .ok_or_else(|| invalid("the request body must be a JSON object"))?
        .remove("litellm");
    serde_json::from_value(value)
        .map_err(|_| invalid("the request does not match the endpoint's schema"))
}

/// The text a count reads: the system prompt, the messages and the tool definitions.
fn countable(req: &CountTokensRequest) -> String {
    let system = req.system.as_ref().map_or("", |system| system.get());
    let messages = serde_json::to_string(&req.messages).unwrap_or_default();
    let tools = req
        .tools
        .as_ref()
        .and_then(|tools| serde_json::to_string(tools).ok())
        .unwrap_or_default();
    format!("{system}{messages}{tools}")
}

impl<A: ApiAuthentication + 'static> CountTokens<A> {
    pub fn new(svc: Arc<PipelineServices<A>>) -> CountTokens<A> {
        CountTokens { svc }
    }

    /// Counts the input tokens of the request `inbound` carries.
    pub async fn run(&self, inbound: Inbound) -> Result<Counted, AppError> {
        let started = Instant::now();
        let mut labels = None;
        let result = self.counted(&inbound, &mut labels).await;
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
        let req = parse(&inbound.body)?;
        let snapshot = svc.snapshot.load();
        let requested = match resolve_requested_model(&snapshot, &principal, &req.model) {
            Resolution::Resolved(resolved) => resolved,
            Resolution::Unavailable(group) => return Err(AppError::ModelUnavailable { group }),
            Resolution::NotFound => return Err(AppError::ModelNotFound),
        };
        let row =
            group_row(&snapshot, &principal, requested.group).ok_or(AppError::ModelNotFound)?;
        let settings = row
            .settings
            .as_ref()
            .ok_or(AppError::ModelUnavailable { group: row.id })?;
        check_wildcard(&snapshot, &principal, row, settings, &requested)?;
        *labels = Some(RequestLabels {
            org: row.owner_org,
            model_group: row.name.clone(),
            provider: "none".to_owned(),
            surface: Surface::CountTokens,
            tenant: tenant_dims(&principal, &[]),
        });
        let ticket = svc
            .admission
            .admit(
                &principal,
                AdmissionShape::COUNT_TOKENS,
                plan(requested.group),
            )
            .await?;
        let ratelimit = ticket.headers().clone();
        let counted = self
            .count(inbound, &principal, &requested, settings, &req)
            .await;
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
        counted.map(|(response, estimated)| Counted {
            response,
            estimated,
            ratelimit,
        })
    }

    async fn count(
        &self,
        inbound: &Inbound,
        principal: &Principal,
        requested: &ResolvedModel,
        settings: &GroupSettings,
        req: &CountTokensRequest,
    ) -> Result<(CountTokensResponse, bool), AppError> {
        let snapshot = self.svc.snapshot.load();
        let rows = group_deployments(&snapshot, principal, requested.group);
        let captured = requested.captured.as_deref();
        if let Some(native) = rows.iter().find(|row| self.counts_natively(row, captured)) {
            let response = self
                .ask(inbound, native, captured, settings, req.clone())
                .await?;
            return Ok((response, false));
        }
        let first = rows
            .first()
            .ok_or(AppError::Routing(RouterError::NoAuthorizedCandidate))?;
        let tokens = self.estimate(first, captured, countable(req)).await;
        Ok((
            CountTokensResponse {
                input_tokens: tokens,
                extra: litellm_protocol::Extra::new(),
            },
            true,
        ))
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
        let port = svc
            .providers
            .get(&ProviderId(row.provider.clone()))
            .and_then(|ports| ports.count_tokens.as_ref())
            .ok_or(AppError::Internal("the deployment cannot count tokens"))?;
        let credentials = svc.credentials.resolve(row, None).await?;
        let policy = call_policy(settings, &RequestControls::default());
        let view = DeploymentView {
            row,
            captured_model: captured,
            base_url: &base,
            provider_params: &row.params.provider,
        };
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
        })
        .await
        .map_err(AppError::Upstream)
    }

    /// The tokens of `text` under the tokenizer the deployment names, else the gateway's
    /// estimate tokenizer; its byte length when none is built in.
    async fn estimate(&self, row: &DeploymentRow, captured: Option<&str>, text: String) -> u64 {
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
                        })
                        .tokenizer
                })
        });
        let name = named.unwrap_or(self.svc.cfg.estimate_tokenizer);
        let fallback = u64::try_from(text.len()).unwrap_or(u64::MAX);
        let Some(tokenizer) = self.svc.tokenizers.get(name) else {
            return fallback;
        };
        let tokenizer = Arc::clone(tokenizer);
        match tokio::task::spawn_blocking(move || tokenizer.count(&text)).await {
            Ok(Ok(count)) => count,
            _ => fallback,
        }
    }
}

/// The plan of a count: the served group and nothing to reserve.
fn plan(group: litellm_domain::ids::ModelGroupId) -> CallPlan {
    CallPlan {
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
