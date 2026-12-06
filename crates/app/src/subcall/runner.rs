//! The in-process entry for subcalls: `CallPipeline::run_internal` with the subcall rules fixed
//! (one attempt, no fallback, not streamed, bounded by a timeout and by the parent's deadline and
//! cancellation), and the failure told apart so the caller can decide what a refused subcall
//! means to it.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use litellm_domain::admission::models::ResolvedModel;
use litellm_domain::billing::{Slot, UsageOrigin};
use litellm_domain::controls::RequestControls;
use litellm_domain::ids::{DeploymentId, ModelGroupId, OrgId, RequestId};
use litellm_domain::money::Money;
use litellm_domain::router::Timeouts;
use litellm_domain::router::timeouts::RequestBudget;
use litellm_domain::usage::Usage;
use litellm_ports::billing::OperationKey;
use litellm_ports::provider::{
    Call, ClientHeaders, DeploymentView, Protocol, ProviderId, ProviderPorts, ResolvedCredentials,
    UnaryResult, UpstreamError, upstream_model_of,
};
use litellm_ports::telemetry::SubCallOutcome;
use litellm_protocol::decisions::{SystemOneRequest, SystemOneResponse};
use litellm_protocol::{chat, embeddings, messages, ocr, rerank};
use serde_json::{Value, json};
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use crate::admission::{AdmissionFailure, JobBudget};
use crate::auth::{Principal, RequestContext, system_principal};
use crate::config::Snapshot;
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::inference::controls::call_policy;
use crate::inference::{
    CallPipeline, CallResponse, ChatEndpoint, EmbeddingsEndpoint, Inbound, InternalCall,
    MessagesEndpoint, OcrEndpoint, PipelineServices, ResponseBody, deployment_url,
};
use crate::platform::decisions::SystemOneEndpoint;
use crate::resources::ResourceRefSet;
use crate::router::{DeploymentNeeds, RouteDecision, RouteRequest, RoutingControls, group_row};

/// The request a subcall belongs to: whose principal it runs as, which request it is a child of,
/// what its usage is booked as, and when the parent gives up.
#[derive(Debug, Clone)]
pub struct SubCallParent {
    pub principal: Arc<Principal>,
    /// The request this call is a child of; `None` for the gateway's own work, which has none.
    pub request_id: Option<RequestId>,
    pub origin: UsageOrigin,
    pub cancel: CancellationToken,
    pub deadline: Instant,
}

impl SubCallParent {
    /// The parent of work the gateway starts itself (a maintenance embedding, §8.23): it runs as
    /// the system team of `org`, or of the platform when `org` is `None`, so it is admitted,
    /// budgeted and audited like any call, and its usage is booked under `origin`. No system
    /// team is a refusal, never a fallback to another identity.
    pub fn system(
        snapshot: &Snapshot,
        org: Option<OrgId>,
        origin: UsageOrigin,
        cancel: CancellationToken,
        deadline: Instant,
    ) -> Result<SubCallParent, SubCallError> {
        let principal = system_principal(snapshot, org)
            .map_err(|_| SubCallError::Internal("no_system_team"))?;
        Ok(SubCallParent {
            principal: Arc::new(principal),
            request_id: None,
            origin,
            cancel,
            deadline,
        })
    }
}

/// How a subcall relates to its parent. An independent call is a request of its own, booked as a
/// child of the parent. A same-part call is another operation of the parent request: it shares
/// the request id and is booked under `part_index`, so the request settles as one and each part
/// keeps its own usage event. Part 0 is the request's own operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubCallShape {
    Independent,
    SamePart { part_index: u32 },
}

/// What a caller may choose about a subcall. Everything else is fixed: one attempt, no
/// fallback, not streamed.
#[derive(Debug, Clone, Copy)]
pub struct SubCallOpts {
    pub timeout: Duration,
    pub shape: SubCallShape,
}

/// Why a subcall gave no answer. A refused admission is told apart from every other failure: the
/// caller decides what a denied subcall means to it, and a denial is never swallowed here.
#[derive(Debug, thiserror::Error)]
pub enum SubCallError {
    #[error("the subcall was not admitted")]
    BudgetDenied(AdmissionFailure),
    #[error("the subcall timed out")]
    Timeout,
    #[error("the upstream failed the subcall")]
    Upstream(UpstreamError),
    #[error("the subcall was cancelled")]
    Cancelled,
    #[error("the subcall failed: {0}")]
    Internal(&'static str),
}

impl From<AppError> for SubCallError {
    fn from(error: AppError) -> SubCallError {
        match error {
            AppError::Admission(failure) => SubCallError::BudgetDenied(failure),
            AppError::Upstream(error) => SubCallError::Upstream(error),
            AppError::Cancelled => SubCallError::Cancelled,
            AppError::ModelNotFound | AppError::ModelUnavailable { .. } | AppError::Routing(_) => {
                SubCallError::Internal("model_unavailable")
            }
            AppError::Auth(_) | AppError::Control(_) | AppError::InvalidRequest { .. } => {
                SubCallError::Internal("rejected")
            }
            _ => SubCallError::Internal("failed"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubCallReply {
    pub text: String,
    /// The arguments of the first tool call the model made, when it made one.
    pub tool_arguments: Option<String>,
    pub tokens_in: u64,
    pub tokens_out: u64,
    /// What the call cost as the ledger priced it (the response cost of the call). `None` when
    /// the call did not report one: an unknown cost is never booked as zero.
    pub cost: Option<Money>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EmbedReply {
    pub vectors: Vec<Vec<f32>>,
    pub tokens_in: u64,
}

/// The text of a document the OCR read, its pages joined in order, and how many pages that was.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OcrReply {
    pub text: String,
    pub pages: usize,
}

/// The inbound of a call the gateway makes itself: it names no credentials and no client, and
/// `cancel` is the only link to whoever started it.
pub(crate) fn internal_inbound(route: &str, cancel: CancellationToken) -> Inbound {
    Inbound {
        creds: None,
        ctx: RequestContext {
            peer: [127, 0, 0, 1].into(),
            client_ip: [127, 0, 0, 1].into(),
            method: "POST".to_owned(),
            route: route.to_owned(),
            trusted_peer: false,
            identity_headers: BTreeMap::new(),
            webhook_headers: BTreeMap::new(),
        },
        headers: Vec::new(),
        api_version: None,
        body: Bytes::from_static(b"{}"),
        request_id: RequestId::from_ulid(Ulid::new()),
        trace: None,
        cancel,
    }
}

pub struct SubCallRunner<A: ApiAuthentication> {
    services: Arc<PipelineServices<A>>,
}

impl<A: ApiAuthentication + 'static> SubCallRunner<A> {
    pub fn new(services: Arc<PipelineServices<A>>) -> SubCallRunner<A> {
        SubCallRunner { services }
    }

    fn call_of(
        parent: &SubCallParent,
        shape: SubCallShape,
        job_budget: Option<JobBudget>,
    ) -> InternalCall {
        let (child_of, part_index) = match shape {
            SubCallShape::Independent => (parent.request_id, 0),
            SubCallShape::SamePart { part_index } => (None, part_index),
        };
        InternalCall {
            parent: child_of.map(|request_id| OperationKey {
                request_id,
                attempt_index: 0,
                part_index: 0,
                slot: Slot::PRIMARY,
            }),
            origin: parent.origin,
            single_attempt: true,
            part_index,
            guarded: false,
            run_gateway_plugins: false,
            job_budget,
        }
    }

    fn request_id_of(
        parent: &SubCallParent,
        shape: SubCallShape,
    ) -> Result<Option<RequestId>, SubCallError> {
        match shape {
            SubCallShape::Independent => Ok(None),
            SubCallShape::SamePart { part_index: 0 } => Err(SubCallError::Internal("part_zero")),
            SubCallShape::SamePart { .. } => parent
                .request_id
                .map(Some)
                .ok_or(SubCallError::Internal("same_part_without_parent")),
        }
    }

    fn window(parent: &SubCallParent, opts: SubCallOpts) -> Result<Duration, SubCallError> {
        let left = parent.deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(SubCallError::Timeout);
        }
        Ok(opts.timeout.min(left))
    }

    /// Runs the call and counts how it ended under the origin of its usage.
    async fn run<E: crate::inference::CallEndpoint>(
        &self,
        parent: &SubCallParent,
        request: E::Req,
        opts: SubCallOpts,
        job_budget: Option<JobBudget>,
    ) -> Result<CallResponse<E>, SubCallError> {
        self.run_with::<E>(parent, request, opts, (job_budget, Vec::new()))
            .await
    }

    /// [`SubCallRunner::run`] with the headers the call is sent with (`headers`, after the job
    /// budget in `extras`): the beta of a native compaction request is one.
    async fn run_with<E: crate::inference::CallEndpoint>(
        &self,
        parent: &SubCallParent,
        request: E::Req,
        opts: SubCallOpts,
        extras: (Option<JobBudget>, Vec<(String, String)>),
    ) -> Result<CallResponse<E>, SubCallError> {
        let result = self.dispatch::<E>(parent, request, opts, extras).await;
        self.services
            .service_metrics
            .subcall(parent.origin, outcome_of(&result));
        result
    }

    async fn dispatch<E: crate::inference::CallEndpoint>(
        &self,
        parent: &SubCallParent,
        request: E::Req,
        opts: SubCallOpts,
        (job_budget, headers): (Option<JobBudget>, Vec<(String, String)>),
    ) -> Result<CallResponse<E>, SubCallError> {
        let window = Self::window(parent, opts)?;
        let shared_request = Self::request_id_of(parent, opts.shape)?;
        let services = Arc::clone(&self.services);
        let principal = Arc::clone(&parent.principal);
        let mut inbound = internal_inbound("/internal/subcall", parent.cancel.child_token());
        inbound.headers = headers;
        if let Some(request_id) = shared_request {
            inbound.request_id = request_id;
        }
        let call = Self::call_of(parent, opts.shape, job_budget);
        let (reply, outcome) = oneshot::channel();
        self.services.tasks.spawn(async move {
            let pipeline = CallPipeline::<E, A>::new(services);
            let result = pipeline
                .run_internal(principal, inbound, request, call)
                .await;
            if reply.send(result).is_err() {
                tracing::debug!("a subcall finished after its caller stopped waiting");
            }
        });
        tokio::select! {
            biased;
            () = parent.cancel.cancelled() => Err(SubCallError::Cancelled),
            () = tokio::time::sleep(window) => Err(SubCallError::Timeout),
            received = outcome => received
                .map_err(|_| SubCallError::Internal("task_lost"))?
                .map_err(SubCallError::from),
        }
    }

    /// A non-streamed chat completion as a child of `parent`, with the model's whole answer
    /// (tool calls included).
    pub async fn chat_completion(
        &self,
        parent: &SubCallParent,
        request: chat::Request,
        opts: SubCallOpts,
    ) -> Result<chat::Response, SubCallError> {
        self.priced_chat_completion(parent, request, opts, None)
            .await
            .map(|(response, _)| response)
    }

    /// [`SubCallRunner::chat_completion`] with what the call cost, and, with `job_budget`, also
    /// admitted against the hard budget of a shadow evaluation leg: a call that would take the leg
    /// past its limit is refused (`BudgetDenied`), never clamped.
    pub async fn priced_chat_completion(
        &self,
        parent: &SubCallParent,
        request: chat::Request,
        opts: SubCallOpts,
        job_budget: Option<JobBudget>,
    ) -> Result<(chat::Response, Option<Money>), SubCallError> {
        if request.stream == Some(true) {
            return Err(SubCallError::Internal("streaming_not_supported"));
        }
        let CallResponse { headers, body, .. } = self
            .run::<ChatEndpoint>(parent, request, opts, job_budget)
            .await?;
        let ResponseBody::Complete(response) = body else {
            return Err(SubCallError::Internal("not_complete"));
        };
        Ok((response, headers.response_cost))
    }

    /// A non-streamed chat completion as a child of `parent`, reduced to its text and usage.
    pub async fn chat(
        &self,
        parent: &SubCallParent,
        request: chat::Request,
        opts: SubCallOpts,
    ) -> Result<SubCallReply, SubCallError> {
        let (response, cost) = self
            .priced_chat_completion(parent, request, opts, None)
            .await?;
        let value = serde_json::to_value(response)
            .map_err(|_| SubCallError::Internal("unreadable_reply"))?;
        let mut reply = reply_of(&value).ok_or(SubCallError::Internal("unreadable_reply"))?;
        reply.cost = cost;
        Ok(reply)
    }

    /// A non-streamed SystemOne question as a child of `parent`: the provider's answer in the
    /// SystemOne form, and what the call cost as the ledger priced it.
    pub async fn system_one(
        &self,
        parent: &SubCallParent,
        request: SystemOneRequest,
        opts: SubCallOpts,
    ) -> Result<(SystemOneResponse, Option<Money>), SubCallError> {
        let CallResponse { headers, body, .. } = self
            .run::<SystemOneEndpoint>(parent, request, opts, None)
            .await?;
        let ResponseBody::Complete(response) = body else {
            return Err(SubCallError::Internal("not_complete"));
        };
        Ok((response, headers.response_cost))
    }

    /// A non-streamed native compaction request (Messages, the `compaction` operation and its beta)
    /// as a child of `parent`: the provider's whole answer, and what the call cost as the ledger
    /// priced it.
    pub async fn summarize(
        &self,
        parent: &SubCallParent,
        request: messages::Request,
        opts: SubCallOpts,
    ) -> Result<(messages::Response, Option<Money>), SubCallError> {
        let headers = vec![(
            "anthropic-beta".to_owned(),
            litellm_domain::smart_routing::complexity::compaction::COMPACTION_BETA.to_owned(),
        )];
        let CallResponse { headers, body, .. } = self
            .run_with::<MessagesEndpoint>(parent, request, opts, (None, headers))
            .await?;
        let ResponseBody::Complete(response) = body else {
            return Err(SubCallError::Internal("not_complete"));
        };
        Ok((response, headers.response_cost))
    }

    /// The embeddings of `request.input` as floats, as a child of `parent`.
    pub async fn embed(
        &self,
        parent: &SubCallParent,
        mut request: embeddings::Request,
        opts: SubCallOpts,
    ) -> Result<EmbedReply, SubCallError> {
        request.encoding_format = Some(embeddings::EncodingFormat::Float);
        let CallResponse { body, .. } = self
            .run::<EmbeddingsEndpoint>(parent, request, opts, None)
            .await?;
        let ResponseBody::Complete(response) = body else {
            return Err(SubCallError::Internal("not_complete"));
        };
        reply_of_embeddings(response)
    }

    /// The text of `request.document` read by OCR, as a child of `parent` (or as another part of
    /// its request with [`SubCallShape::SamePart`]).
    pub async fn ocr(
        &self,
        parent: &SubCallParent,
        request: ocr::Request,
        opts: SubCallOpts,
    ) -> Result<OcrReply, SubCallError> {
        let CallResponse { body, .. } =
            self.run::<OcrEndpoint>(parent, request, opts, None).await?;
        let ResponseBody::Complete(response) = body else {
            return Err(SubCallError::Internal("not_complete"));
        };
        let mut pages = response.pages;
        pages.sort_by_key(|page| page.index);
        Ok(OcrReply {
            pages: pages.len(),
            text: pages
                .into_iter()
                .map(|page| page.markdown)
                .collect::<Vec<_>>()
                .join("\n\n"),
        })
    }
}

/// The metric outcome of a subcall result.
fn outcome_of<T>(result: &Result<T, SubCallError>) -> SubCallOutcome {
    match result {
        Ok(_) => SubCallOutcome::Ok,
        Err(SubCallError::BudgetDenied(_)) => SubCallOutcome::Denied,
        Err(SubCallError::Timeout) => SubCallOutcome::Timeout,
        Err(SubCallError::Upstream(_)) => SubCallOutcome::Upstream,
        Err(SubCallError::Cancelled) => SubCallOutcome::Cancelled,
        Err(SubCallError::Internal(_)) => SubCallOutcome::Failed,
    }
}

fn reply_of(response: &Value) -> Option<SubCallReply> {
    let message = response.pointer("/choices/0/message")?;
    let text = message
        .get("content")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let tool_arguments = message
        .pointer("/tool_calls/0/function/arguments")
        .and_then(Value::as_str)
        .map(str::to_owned);
    if text.is_none() && tool_arguments.is_none() {
        return None;
    }
    let count = |pointer: &str| {
        response
            .pointer(pointer)
            .and_then(Value::as_u64)
            .unwrap_or_default()
    };
    Some(SubCallReply {
        text: text.unwrap_or_default(),
        tool_arguments,
        tokens_in: count("/usage/prompt_tokens"),
        tokens_out: count("/usage/completion_tokens"),
        cost: None,
    })
}

/// The float vectors of an embeddings response in input order, and the prompt tokens it reports.
fn reply_of_embeddings(response: embeddings::Response) -> Result<EmbedReply, SubCallError> {
    let mut data = response.data;
    data.sort_by_key(|embedding| embedding.index);
    let vectors = data
        .into_iter()
        .map(|embedding| match embedding.embedding {
            embeddings::Vector::Floats(floats) => {
                Some(floats.into_iter().map(|f| f as f32).collect())
            }
            embeddings::Vector::Base64(_) => None,
        })
        .collect::<Option<Vec<Vec<f32>>>>()
        .ok_or(SubCallError::Internal("unreadable_reply"))?;
    Ok(EmbedReply {
        vectors,
        tokens_in: response.usage.prompt_tokens.unwrap_or_default(),
    })
}

/// What [`SubCallRunner::embed_unbooked`] needs of the request it embeds for.
pub struct UnbookedEmbed<'a> {
    pub principal: &'a Principal,
    pub group: ModelGroupId,
    pub texts: Vec<String>,
    pub deadline: Instant,
    pub cancel: CancellationToken,
}

/// An embedding made without booking an operation, and the deployment that served it, so the
/// operation that pays for it can price it as served.
#[derive(Debug, Clone, PartialEq)]
pub struct UnbookedReply {
    pub reply: EmbedReply,
    pub deployment: DeploymentId,
    pub provider: String,
    pub model: String,
}

/// What [`SubCallRunner::rerank_unbooked`] needs of the request it ranks for. The model of
/// `request` is replaced by the upstream model of the deployment the router picks.
pub struct UnbookedRerank<'a> {
    pub principal: &'a Principal,
    pub group: ModelGroupId,
    pub request: rerank::Request,
    pub deadline: Instant,
    pub cancel: CancellationToken,
}

/// A rerank made without booking an operation: the response, the usage the adapter reported, and
/// the deployment that served it, so the operation that pays for it can price it as served.
#[derive(Debug, Clone)]
pub struct UnbookedRerankReply {
    pub response: rerank::Response,
    pub usage: Usage,
    pub documents: usize,
    pub deployment: DeploymentId,
    pub provider: String,
    pub model: String,
}

/// A deployment the router picked for a call that books nothing, and what the call to its adapter
/// needs besides the request: the base URL, the credentials, the timeouts and the time left. The
/// decision stays here so that the attempt counts as in flight until the call ends.
struct Routed {
    decision: RouteDecision,
    base: url::Url,
    credentials: ResolvedCredentials,
    timeouts: Timeouts,
    left: Duration,
}

impl<A: ApiAuthentication + 'static> SubCallRunner<A> {
    /// The deployment of `group` the router picks for `protocol`, with its credentials, for a
    /// call that books nothing. The one place unbooked calls route and resolve credentials; one
    /// attempt, no fallback, bounded by `deadline`.
    async fn route_unbooked(
        &self,
        principal: &Principal,
        group: ModelGroupId,
        (protocol, estimated_tokens): (Protocol, u64),
        deadline: Instant,
    ) -> Result<Routed, SubCallError> {
        let svc = &*self.services;
        let snapshot = svc.snapshot.load();
        let row = group_row(&snapshot, principal, group)
            .ok_or(SubCallError::Internal("model_unavailable"))?;
        let settings = row
            .settings
            .as_ref()
            .ok_or(SubCallError::Internal("model_unavailable"))?;
        let policy = call_policy(settings, &RequestControls::default());
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(SubCallError::Timeout);
        }
        let now_ms = u64::try_from(svc.clock.now().as_millisecond()).unwrap_or(0);
        let routing = RoutingControls {
            deployment_id: None,
            needs: DeploymentNeeds::default(),
        };
        let (excluded, resources) = (BTreeSet::new(), ResourceRefSet::default());
        let decision = svc
            .router
            .route_with_affinity(
                &RouteRequest {
                    principal,
                    group: ResolvedModel {
                        group,
                        captured: None,
                    },
                    protocol,
                    controls: &routing,
                    continuity: None,
                    origin: None,
                    affinity: None,
                    estimated_tokens,
                    budget: RequestBudget {
                        deadline_ms: now_ms
                            .saturating_add(u64::try_from(left.as_millis()).unwrap_or(u64::MAX)),
                    },
                    tags: Vec::new(),
                    user_agent: None,
                    region: None,
                    lar1: None,
                    excluded: &excluded,
                    resources: &resources,
                },
                None,
            )
            .await
            .map_err(|_| SubCallError::Internal("model_unavailable"))?;
        if decision.bridge.is_some() {
            return Err(SubCallError::Internal("model_unavailable"));
        }
        let base = deployment_url(&decision.deployment)
            .ok_or(SubCallError::Internal("model_unavailable"))?;
        let credentials = svc.credentials.resolve(&decision.deployment, None).await?;
        Ok(Routed {
            decision,
            base,
            credentials,
            timeouts: policy.timeouts,
            left,
        })
    }

    /// The call of `routed`'s adapter that `invoke` makes (it picks the port of its endpoint
    /// family off the provider's ports), bounded by the deadline and the cancellation. One attempt.
    async fn call_unbooked<Req, Resp, F>(
        &self,
        routed: &Routed,
        request: Req,
        (cancel, deadline): (&CancellationToken, Instant),
        (operation, invoke): (&'static str, F),
    ) -> Result<(Resp, Usage), SubCallError>
    where
        F: for<'a> FnOnce(&'a ProviderPorts, Call<'a, Req>) -> Option<UnaryResult<'a, Resp>>,
    {
        let deployment = &routed.decision.deployment;
        let ports = self
            .services
            .providers
            .get(&ProviderId(deployment.provider.clone()))
            .ok_or(SubCallError::Internal("model_unavailable"))?;
        let view = DeploymentView {
            row: deployment,
            captured_model: None,
            base_url: &routed.base,
            provider_params: &deployment.params.provider,
            flags: None,
        };
        let span = tracing::info_span!(
            "provider.call",
            "gen_ai.operation.name" = operation,
            "gen_ai.provider.name" = %deployment.provider,
        );
        let pending = invoke(
            ports,
            Call {
                request,
                deployment: &view,
                credentials: &routed.credentials,
                timeouts: routed.timeouts,
                request_budget: deadline,
                cancel: cancel.clone(),
                span: &span,
                attempt_index: 0,
                session_id: None,
                client_headers: ClientHeaders::default(),
            },
        )
        .ok_or(SubCallError::Internal("model_unavailable"))?;
        tokio::select! {
            biased;
            () = cancel.cancelled() => Err(SubCallError::Cancelled),
            () = tokio::time::sleep(routed.left) => Err(SubCallError::Timeout),
            result = pending => result.map_err(SubCallError::Upstream),
        }
    }

    /// The embeddings of `call.texts` from the model group `call.group`, run on the provider
    /// adapter of the deployment the router picks, with nothing booked: no admission, no
    /// operation, no usage event. The caller owns the money side: an attached operation of the
    /// request (§8.18.8) that was admitted with it and settles what this reports. Use
    /// [`SubCallRunner::embed`] for a call that must be booked as its own operation. One attempt,
    /// no fallback, bounded by the deadline and cancellation of the request.
    pub async fn embed_unbooked(
        &self,
        call: UnbookedEmbed<'_>,
    ) -> Result<UnbookedReply, SubCallError> {
        let chars: usize = call.texts.iter().map(String::len).sum();
        let routed = self
            .route_unbooked(
                call.principal,
                call.group,
                (
                    Protocol::Embeddings,
                    u64::try_from(chars).unwrap_or(u64::MAX),
                ),
                call.deadline,
            )
            .await?;
        let deployment = &routed.decision.deployment;
        let request: embeddings::Request = serde_json::from_value(
            json!({ "model": upstream_model_of(deployment, None), "input": call.texts }),
        )
        .map_err(|_| SubCallError::Internal("rejected"))?;
        let (response, usage) = self
            .call_unbooked(
                &routed,
                request,
                (&call.cancel, call.deadline),
                ("embeddings", |ports, call| {
                    ports.embeddings.as_ref().map(|port| port.embed(call))
                }),
            )
            .await?;
        let mut reply = reply_of_embeddings(response)?;
        reply.tokens_in = reply
            .tokens_in
            .max(usage.input_uncached.saturating_add(usage.cache_read));
        Ok(UnbookedReply {
            reply,
            deployment: deployment.id,
            provider: deployment.provider.clone(),
            model: upstream_model_of(deployment, None).into_owned(),
        })
    }

    /// The documents of `call.request` ranked against its query by the model group `call.group`,
    /// run on the provider adapter of the deployment the router picks, with nothing booked (see
    /// [`SubCallRunner::embed_unbooked`], whose routing and credentials this shares).
    pub async fn rerank_unbooked(
        &self,
        call: UnbookedRerank<'_>,
    ) -> Result<UnbookedRerankReply, SubCallError> {
        let mut request = call.request;
        let chars: usize = request
            .documents
            .iter()
            .map(|document| document.to_string().len())
            .sum::<usize>()
            .saturating_add(request.query.len());
        let routed = self
            .route_unbooked(
                call.principal,
                call.group,
                (Protocol::Rerank, u64::try_from(chars).unwrap_or(u64::MAX)),
                call.deadline,
            )
            .await?;
        let deployment = &routed.decision.deployment;
        let documents = request.documents.len();
        request.model = upstream_model_of(deployment, None).into_owned();
        let (response, usage) = self
            .call_unbooked(
                &routed,
                request,
                (&call.cancel, call.deadline),
                ("rerank", |ports, call| {
                    ports.families.rerank.as_ref().map(|port| port.rerank(call))
                }),
            )
            .await?;
        Ok(UnbookedRerankReply {
            response,
            usage,
            documents,
            deployment: deployment.id,
            provider: deployment.provider.clone(),
            model: upstream_model_of(deployment, None).into_owned(),
        })
    }
}
