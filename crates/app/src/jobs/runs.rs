//! Eval runs, assistants runs and background interactions (design §8.18.3 D): creation priced from
//! a bound the request proves, the provider calls of each kind of job, and the reads of the run
//! or interaction a job stands for.
//!
//! A run names resources the caller owns. The gateway reads them from its own rows, runs the job
//! on the deployment that holds all of them, and sends the provider its own ids, never the ids
//! the client wrote. The ids the provider answers with are not shown to the client: every view is
//! built from the job's row and a list of fields that carry no id.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_domain::billing::SettlementBasis;
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{
    BoundInputs, Unboundable, UpperBound, priced_upper_bound, token_bound_usage,
};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::ids::{DeploymentId, ModelGroupId, RequestId};
use litellm_domain::jobs::{JobKind, JobTerminal};
use litellm_domain::managed::ManagedId;
use litellm_domain::money::Money;
use litellm_domain::ratelimit::InputTokens;
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_domain::state::async_job::AsyncJobState;
use litellm_domain::usage::Usage;
use litellm_ports::async_jobs::AsyncJobRow;
use litellm_ports::clock::Clock;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Call, CancelAck, DeploymentView, FamilyPorts, JobPoll, ProviderId, ProviderJobRef,
    ProviderRegistry, ProviderResourceRef, UpstreamError, upstream_model_of,
};
use litellm_protocol::assistants::RunStage;
use litellm_protocol::evals::RunPhase;
use litellm_protocol::interactions::InteractionStage;
use litellm_protocol::{Extra, Nullable, assistants, evals, interactions};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use super::async_jobs::{
    AsyncJobService, ChildOf, Finalized, JobAdmission, JobCreate, JobEndpoint, JobTarget,
    authorize_deployment, current_price_version, resolve_group, sanitize_status,
};
use crate::auth::Principal;
use crate::catalog::lookup;
use crate::config::{Snapshot, SnapshotHandle};
use crate::error::AppError;
use crate::inference::reject_interaction_pointers;
use crate::resources::ManagedResourceService;
use crate::resources::files::{base_url, gateway_fault, view_of};
use crate::resources::misc::{ASSISTANT, EVAL, EVAL_RUN, THREAD, references, rewritten};
use crate::router::group_deployments;

const REQUIRES_ACTION: &str = "requires_action";
const FILE: &str = "file";
const BYTES_PER_TOKEN_FLOOR: u64 = 1;

fn invalid(reason: &str) -> AppError {
    AppError::InvalidRequest {
        reason: reason.to_owned(),
    }
}

#[derive(Clone)]
struct Providers {
    registry: Arc<ProviderRegistry>,
    timeouts: Timeouts,
    budget: Duration,
}

impl Providers {
    fn port<P: ?Sized>(
        &self,
        row: &DeploymentRow,
        pick: for<'p> fn(&'p FamilyPorts) -> Option<&'p Arc<P>>,
    ) -> Result<Arc<P>, UpstreamError> {
        self.registry
            .get(&ProviderId(row.provider.clone()))
            .and_then(|ports| pick(&ports.families).cloned())
            .ok_or_else(|| gateway_fault(UpstreamErrorClass::BadRequest))
    }

    fn serves(&self, row: &DeploymentRow, has: fn(&FamilyPorts) -> bool) -> bool {
        self.registry
            .get(&ProviderId(row.provider.clone()))
            .is_some_and(|ports| has(&ports.families))
    }

    fn call<'a, R>(
        &self,
        request: R,
        target: &'a JobTarget<'a>,
        view: &'a DeploymentView<'a>,
        span: &'a tracing::Span,
    ) -> Call<'a, R> {
        Call {
            request,
            deployment: view,
            credentials: target.credentials,
            timeouts: self.timeouts,
            request_budget: Instant::now() + self.budget,
            cancel: CancellationToken::new(),
            span,
            attempt_index: 0,
            session_id: None,
            client_headers: litellm_ports::provider::ClientHeaders::default(),
        }
    }
}

fn unprovable(why: &'static str, deployment: DeploymentId) -> UpstreamError {
    tracing::warn!(event = "job_usage_unprovable", why, %deployment);
    gateway_fault(UpstreamErrorClass::Server)
}

fn token_bound(
    snapshot: &Snapshot,
    deployment: &DeploymentRow,
    model: &str,
    input: u64,
    output: u64,
    version: PriceVersion,
    now: Timestamp,
) -> Result<UpperBound, Unboundable> {
    let entry = snapshot
        .catalog
        .as_deref()
        .and_then(|catalog| lookup(catalog, &deployment.provider, model))
        .ok_or(Unboundable {
            unit: "cost",
            reason: "price_missing",
        })?;
    let ctx = PricingContext {
        at: now,
        explicit_cache: false,
        price_version: version,
    };
    let inputs = BoundInputs {
        input_tokens: Some(input),
        output_cap: Some(output),
        n: 1,
        ..BoundInputs::default()
    };
    let prices = &entry.lowered.prices;
    let adjustments = &entry.lowered.adjustments;
    let usage = token_bound_usage(prices, adjustments, &inputs, &Usage::estimated(), &ctx)?;
    priced_upper_bound(prices, adjustments, &usage, &ctx).map(|(bound, _)| bound)
}

fn catalog_caps<'a>(
    snapshot: &'a Snapshot,
    deployment: &DeploymentRow,
    model: &str,
) -> Option<&'a litellm_domain::cost::catalog::Capabilities> {
    snapshot
        .catalog
        .as_deref()
        .and_then(|catalog| lookup(catalog, &deployment.provider, model))
        .map(|entry| &entry.capabilities)
}

fn token_admission(
    bound: Result<UpperBound, Unboundable>,
    version: PriceVersion,
    metadata: Value,
    input: u64,
    output: u64,
) -> JobAdmission {
    JobAdmission {
        input: InputTokens {
            uncached: input,
            cache_read: 0,
        },
        max_output: output,
        ..JobAdmission::for_service(bound, version, metadata)
    }
}

fn status_label(live: Option<&str>, row: &AsyncJobRow) -> String {
    live.or(row.provider_status.as_deref())
        .map_or_else(|| "queued".to_owned(), sanitize_status)
}

fn meta_text<'a>(row: &'a AsyncJobRow, key: &str) -> Option<&'a str> {
    row.metadata.get(key).and_then(Value::as_str)
}

fn copy_fields(from: &Extra, allowed: &[&str], into: &mut Extra) {
    from.iter()
        .filter(|(key, _)| allowed.contains(&key.as_str()))
        .for_each(|(key, value)| {
            into.insert(key.clone(), value.clone());
        });
}

async fn read_back<E: JobEndpoint>(
    jobs: &AsyncJobService,
    endpoint: &E,
    kind: JobKind,
    raw: &str,
    principal: &Principal,
) -> Option<E::Status> {
    let (_, open) = jobs.opened(kind, raw, principal).await.ok()?;
    match endpoint.poll(&open.target(), &open.reference).await {
        Ok(JobPoll::Running(status) | JobPoll::Terminal(status, _)) => Some(status),
        Ok(JobPoll::NotFound) => None,
        Err(error) => {
            tracing::warn!(event = "job_read_back_failed", class = ?error.class,
                status = ?error.status, kind = kind.name());
            None
        }
    }
}

fn running_states(state: AsyncJobState) -> bool {
    matches!(
        state,
        AsyncJobState::Running | AsyncJobState::Cancelling | AsyncJobState::Finalizing
    )
}

/// The eval, the data source and the placement of a new eval run, before any money is reserved.
pub struct EvalRunCreate {
    pub eval: ProviderResourceRef,
    pub body: evals::CreateRunRequest,
}

/// The provider calls of eval runs.
pub struct EvalRunsEndpoint {
    up: Providers,
}

impl EvalRunsEndpoint {
    pub fn new(
        registry: Arc<ProviderRegistry>,
        timeouts: Timeouts,
        budget: Duration,
    ) -> EvalRunsEndpoint {
        EvalRunsEndpoint {
            up: Providers {
                registry,
                timeouts,
                budget,
            },
        }
    }

    fn serves(&self, row: &DeploymentRow) -> bool {
        self.up.serves(row, |f| f.evals.is_some())
    }
}

fn eval_poll(run: evals::EvalRun) -> JobPoll<evals::EvalRun> {
    match run.status.phase() {
        RunPhase::Active => JobPoll::Running(run),
        RunPhase::Completed => JobPoll::Terminal(run, JobTerminal::Completed),
        RunPhase::Failed => JobPoll::Terminal(run, JobTerminal::Failed),
        RunPhase::Canceled => JobPoll::Terminal(run, JobTerminal::Cancelled),
        RunPhase::Unknown => {
            tracing::warn!(
                event = "eval_run_status_unrecognised",
                status = run.status.as_str()
            );
            JobPoll::Running(run)
        }
    }
}

fn reported(run: &evals::EvalRun) -> bool {
    run.per_model_usage
        .value()
        .is_some_and(|usage| !usage.is_empty())
}

impl JobEndpoint for EvalRunsEndpoint {
    type Create = EvalRunCreate;
    type Status = evals::EvalRun;
    const KIND: JobKind = JobKind::EvalRun;
    const PREFIX: &'static str = "evalrun";

    fn submit<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        req: &'a EvalRunCreate,
    ) -> BoxFuture<'a, Result<ProviderJobRef, UpstreamError>> {
        Box::pin(async move {
            let port = self.up.port(target.deployment, |f| f.evals.as_ref())?;
            let base = base_url(target.deployment)?;
            let view = view_of(target.deployment, &base);
            let span =
                tracing::info_span!("provider.evals.run", deployment = %target.deployment.id);
            let call = self.up.call(req.body.clone(), target, &view, &span);
            port.submit_run(&req.eval, call).await
        })
    }

    fn poll<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        job: &'a ProviderJobRef,
    ) -> BoxFuture<'a, Result<JobPoll<evals::EvalRun>, UpstreamError>> {
        Box::pin(async move {
            let port = self.up.port(target.deployment, |f| f.evals.as_ref())?;
            let base = base_url(target.deployment)?;
            let view = view_of(target.deployment, &base);
            Ok(match port.poll_run(&view, target.credentials, job).await? {
                JobPoll::Running(run) | JobPoll::Terminal(run, _) => eval_poll(run),
                JobPoll::NotFound => JobPoll::NotFound,
            })
        })
    }

    fn cancel<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        job: &'a ProviderJobRef,
    ) -> BoxFuture<'a, Result<CancelAck, UpstreamError>> {
        Box::pin(async move {
            let port = self.up.port(target.deployment, |f| f.evals.as_ref())?;
            let base = base_url(target.deployment)?;
            let view = view_of(target.deployment, &base);
            port.cancel_run(&view, target.credentials, job).await
        })
    }

    fn finalize<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        job: &'a ProviderJobRef,
        status: &'a evals::EvalRun,
        terminal: JobTerminal,
    ) -> BoxFuture<'a, Result<Finalized, UpstreamError>> {
        Box::pin(async move {
            let deployment = target.deployment.id;
            let (usage, basis) = match (terminal, reported(status)) {
                (JobTerminal::Completed | JobTerminal::Cancelled | JobTerminal::Failed, true) => {
                    let port = self.up.port(target.deployment, |f| f.evals.as_ref())?;
                    let base = base_url(target.deployment)?;
                    let view = view_of(target.deployment, &base);
                    let usage = port
                        .finalize_run(&view, target.credentials, job, status)
                        .await?;
                    (usage, SettlementBasis::Authoritative)
                }
                (JobTerminal::Failed, false) => (Usage::default(), SettlementBasis::ProvenZero),
                (
                    JobTerminal::Completed
                    | JobTerminal::Cancelled
                    | JobTerminal::Expired
                    | JobTerminal::Stopped,
                    false,
                )
                | (JobTerminal::Expired | JobTerminal::Stopped, true) => {
                    return Err(unprovable("run ended without reported usage", deployment));
                }
            };
            Ok(Finalized {
                usage,
                basis,
                evidence: None,
                derived: Vec::new(),
            })
        })
    }

    fn label(status: &evals::EvalRun) -> String {
        status.status.as_str().to_owned()
    }
}

struct DataSource {
    rows: Option<u64>,
    bytes: u64,
}

fn data_source(source: &Value) -> DataSource {
    let content = source
        .pointer("/source/content")
        .filter(|_| source.pointer("/source/type").and_then(Value::as_str) == Some("file_content"))
        .and_then(Value::as_array);
    match content {
        Some(items) => DataSource {
            rows: u64::try_from(items.len()).ok(),
            bytes: serde_json::to_vec(items)
                .ok()
                .and_then(|bytes| u64::try_from(bytes.len()).ok())
                .unwrap_or(u64::MAX),
        },
        None => DataSource {
            rows: None,
            bytes: 0,
        },
    }
}

fn eval_view(row: &AsyncJobRow, live: Option<&evals::EvalRun>) -> Result<evals::EvalRun, AppError> {
    let status = serde_json::from_value(Value::String(status_label(
        live.map(|run| run.status.as_str()),
        row,
    )))
    .map_err(|_| AppError::Internal("a run status could not be built"))?;
    let mut extra = Extra::new();
    extra.insert("created_at".to_owned(), json!(row.created_at.as_second()));
    Ok(evals::EvalRun {
        id: row.job.to_string(),
        status,
        object: Some("eval.run".to_owned()),
        eval_id: meta_text(row, "eval").map(str::to_owned),
        model: None,
        per_model_usage: live.map_or(Nullable::Null, |run| run.per_model_usage.clone()),
        extra,
    })
}

pub struct EvalRunsService {
    jobs: Arc<AsyncJobService>,
    endpoint: Arc<EvalRunsEndpoint>,
    resources: Arc<ManagedResourceService>,
    snapshot: SnapshotHandle,
    clock: Arc<dyn Clock>,
}

impl EvalRunsService {
    pub fn new(
        jobs: Arc<AsyncJobService>,
        endpoint: Arc<EvalRunsEndpoint>,
        resources: Arc<ManagedResourceService>,
        snapshot: SnapshotHandle,
        clock: Arc<dyn Clock>,
    ) -> EvalRunsService {
        EvalRunsService {
            jobs,
            endpoint,
            resources,
            snapshot,
            clock,
        }
    }

    /// Starts a run of the eval `eval_raw` (`POST /v1/evals/{id}/runs`).
    pub async fn create(
        &self,
        principal: &Principal,
        request_id: RequestId,
        eval_raw: &str,
        body: evals::CreateRunRequest,
    ) -> Result<evals::EvalRun, AppError> {
        let eval = self.resources.get(eval_raw, principal).await?;
        if eval.kind != EVAL {
            return Err(AppError::NotFound);
        }
        let mut ids = vec![eval_raw.to_owned()];
        ids.extend(references(&body)?);
        let refs = self.resources.resolve_refs(&ids, principal).await?;
        if refs
            .refs()
            .iter()
            .any(|found| found.id != eval.id && found.kind != FILE)
        {
            return Err(AppError::NotFound);
        }
        let snapshot = self.snapshot.load();
        let deployment = eval
            .placement
            .iter()
            .flat_map(|group| group_deployments(&snapshot, principal, *group))
            .find(|d| refs.allows(d.id) && self.endpoint.serves(d))
            .ok_or(AppError::ModelNotFound)?;
        let provider_eval = refs
            .rewriter_for(deployment.id)
            .to_provider(eval_raw)
            .map_err(|_| AppError::NotFound)?
            .clone();
        let provider_body = rewritten(&body, &refs, deployment.id)
            .map_err(|_| invalid("a referenced file is not on the deployment of the eval"))?;
        let version = current_price_version(&snapshot)?;
        let source = data_source(&body.data_source);
        let bound = self.bound(&snapshot, &deployment, &source, version);
        let metadata = json!({ "eval": eval_raw, "rows": source.rows });
        let per_row = catalog_caps(&snapshot, &deployment, &deployment.upstream_model)
            .and_then(|caps| caps.max_output_tokens)
            .unwrap_or(0);
        let output = source.rows.map_or(0, |rows| rows.saturating_mul(per_row));
        let input = source.bytes.div_ceil(BYTES_PER_TOKEN_FLOOR);
        let admission = JobAdmission {
            child_of: Some(ChildOf {
                parent: eval.id.clone(),
                parent_provider: provider_eval.clone(),
            }),
            ..token_admission(bound, version, metadata, input, output)
        };
        let created = EvalRunCreate {
            eval: provider_eval,
            body: provider_body,
        };
        let row = self
            .jobs
            .create(
                &*self.endpoint,
                JobCreate {
                    principal,
                    request_id,
                    group: deployment.model_group_id,
                    deployment: &deployment,
                    req: &created,
                    admission,
                },
            )
            .await?;
        eval_view(&row, None)
    }

    fn bound(
        &self,
        snapshot: &Snapshot,
        deployment: &DeploymentRow,
        source: &DataSource,
        version: PriceVersion,
    ) -> Result<UpperBound, Unboundable> {
        let rows = source.rows.ok_or(Unboundable {
            unit: "eval_rows",
            reason: "unknown",
        })?;
        let per_row = catalog_caps(snapshot, deployment, &deployment.upstream_model)
            .and_then(|caps| caps.max_output_tokens)
            .ok_or(Unboundable {
                unit: "output_text",
                reason: "max_output_tokens_missing",
            })?;
        let output = rows.checked_mul(per_row).ok_or(Unboundable {
            unit: "output_text",
            reason: "overflow",
        })?;
        token_bound(
            snapshot,
            deployment,
            &deployment.upstream_model,
            source.bytes.div_ceil(BYTES_PER_TOKEN_FLOOR),
            output,
            version,
            self.clock.now(),
        )
    }

    /// Asks the provider to stop a run (`POST /v1/evals/{id}/runs/{run}`).
    pub async fn cancel(
        &self,
        principal: &Principal,
        eval_raw: &str,
        run_raw: &str,
    ) -> Result<evals::EvalRun, AppError> {
        let eval = self.resources.get(eval_raw, principal).await?;
        let run = self.resources.get(run_raw, principal).await?;
        if eval.kind != EVAL || run.kind != EVAL_RUN || run.parent.as_ref() != Some(&eval.id) {
            return Err(AppError::NotFound);
        }
        let row = self
            .jobs
            .cancel(JobKind::EvalRun, run_raw, principal)
            .await?;
        eval_view(&row, None)
    }
}

/// How a run call reaches the provider: a new run, or the continuation of one that stopped for
/// tool outputs.
pub enum RunCreate {
    Start {
        thread: ProviderResourceRef,
        body: Box<assistants::CreateRunRequest>,
    },
    Continue {
        thread: ProviderResourceRef,
        run: ProviderJobRef,
        body: assistants::SubmitToolOutputsRequest,
    },
}

/// The provider calls of assistants runs.
pub struct AssistantsRunsEndpoint {
    up: Providers,
}

impl AssistantsRunsEndpoint {
    pub fn new(
        registry: Arc<ProviderRegistry>,
        timeouts: Timeouts,
        budget: Duration,
    ) -> AssistantsRunsEndpoint {
        AssistantsRunsEndpoint {
            up: Providers {
                registry,
                timeouts,
                budget,
            },
        }
    }

    fn serves(&self, row: &DeploymentRow) -> bool {
        self.up.serves(row, |f| f.assistants.is_some())
    }
}

/// The tokens of a run that earlier phases already settled. A run that went through
/// `requires_action` reports one usage for the whole run, so each phase settles only what
/// the earlier ones did not.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Tokens {
    prompt: u64,
    completion: u64,
}

const PRIOR_PROMPT: &str = "prior_prompt_tokens";
const PRIOR_COMPLETION: &str = "prior_completion_tokens";

impl Tokens {
    fn carried(metadata: &Value) -> Tokens {
        let read = |key: &str| metadata.get(key).and_then(Value::as_u64).unwrap_or(0);
        Tokens {
            prompt: read(PRIOR_PROMPT),
            completion: read(PRIOR_COMPLETION),
        }
    }

    /// What `total` adds to `self`, and whether it adds a non-negative amount of every kind. A
    /// total below what was settled cannot be explained: it settles what is left of it, as
    /// partial evidence.
    fn rest_of(self, total: &assistants::RunUsage) -> (Tokens, bool) {
        let prompt = total.prompt_tokens.checked_sub(self.prompt);
        let completion = total.completion_tokens.checked_sub(self.completion);
        (
            Tokens {
                prompt: prompt.unwrap_or(0),
                completion: completion.unwrap_or(0),
            },
            prompt.is_some() && completion.is_some(),
        )
    }

    /// The tokens settled once a phase that stopped with `live` is settled on top of `self`.
    fn after(self, live: &assistants::Run) -> Tokens {
        match live.usage.value() {
            Some(total) if self.rest_of(total).1 => Tokens {
                prompt: total.prompt_tokens,
                completion: total.completion_tokens,
            },
            _ => self,
        }
    }
}

fn run_poll(run: assistants::Run) -> JobPoll<assistants::Run> {
    match run.stage() {
        RunStage::Active => JobPoll::Running(run),
        RunStage::RequiresAction => JobPoll::Terminal(run, JobTerminal::Stopped),
        RunStage::Completed => JobPoll::Terminal(run, JobTerminal::Completed),
        RunStage::Failed => JobPoll::Terminal(run, JobTerminal::Failed),
        RunStage::Cancelled => JobPoll::Terminal(run, JobTerminal::Cancelled),
        RunStage::Expired => JobPoll::Terminal(run, JobTerminal::Expired),
        RunStage::Unknown => {
            tracing::warn!(
                event = "assistants_run_status_unrecognised",
                status = run.status
            );
            JobPoll::Running(run)
        }
    }
}

impl JobEndpoint for AssistantsRunsEndpoint {
    type Create = RunCreate;
    type Status = assistants::Run;
    const KIND: JobKind = JobKind::AssistantsRun;
    const PREFIX: &'static str = "run";

    fn submit<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        req: &'a RunCreate,
    ) -> BoxFuture<'a, Result<ProviderJobRef, UpstreamError>> {
        Box::pin(async move {
            let port = self.up.port(target.deployment, |f| f.assistants.as_ref())?;
            let base = base_url(target.deployment)?;
            let view = view_of(target.deployment, &base);
            let span =
                tracing::info_span!("provider.assistants.run", deployment = %target.deployment.id);
            match req {
                RunCreate::Start { thread, body } => {
                    let call = self.up.call(body.as_ref().clone(), target, &view, &span);
                    port.submit_run(thread, call).await
                }
                RunCreate::Continue { thread, run, body } => {
                    let call = self.up.call(body.clone(), target, &view, &span);
                    port.submit_tool_outputs(thread, run, call).await
                }
            }
        })
    }

    fn poll<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        job: &'a ProviderJobRef,
    ) -> BoxFuture<'a, Result<JobPoll<assistants::Run>, UpstreamError>> {
        Box::pin(async move {
            let port = self.up.port(target.deployment, |f| f.assistants.as_ref())?;
            let base = base_url(target.deployment)?;
            let view = view_of(target.deployment, &base);
            Ok(match port.poll_run(&view, target.credentials, job).await? {
                JobPoll::Running(run) | JobPoll::Terminal(run, _) => run_poll(run),
                JobPoll::NotFound => JobPoll::NotFound,
            })
        })
    }

    fn cancel<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        job: &'a ProviderJobRef,
    ) -> BoxFuture<'a, Result<CancelAck, UpstreamError>> {
        Box::pin(async move {
            let port = self.up.port(target.deployment, |f| f.assistants.as_ref())?;
            let base = base_url(target.deployment)?;
            let view = view_of(target.deployment, &base);
            port.cancel_run(&view, target.credentials, job).await
        })
    }

    fn finalize<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        job: &'a ProviderJobRef,
        status: &'a assistants::Run,
        terminal: JobTerminal,
    ) -> BoxFuture<'a, Result<Finalized, UpstreamError>> {
        Box::pin(async move {
            let deployment = target.deployment.id;
            let (usage, basis) = match (status.usage.value(), terminal) {
                (Some(total), _) => {
                    let port = self.up.port(target.deployment, |f| f.assistants.as_ref())?;
                    let base = base_url(target.deployment)?;
                    let view = view_of(target.deployment, &base);
                    let mut usage = port
                        .finalize_run(&view, target.credentials, job, status)
                        .await?;
                    let prior = Tokens::carried(target.metadata);
                    let (settled, exact) = prior.rest_of(total);
                    usage.input_uncached = settled.prompt;
                    usage.output_text = settled.completion;
                    let basis = if exact {
                        SettlementBasis::Authoritative
                    } else {
                        SettlementBasis::PartialEvidence
                    };
                    (usage, basis)
                }
                (None, JobTerminal::Failed) => (Usage::default(), SettlementBasis::ProvenZero),
                (None, _) if status.stage() == RunStage::RequiresAction => {
                    (Usage::default(), SettlementBasis::PartialEvidence)
                }
                (None, _) => {
                    return Err(unprovable("run ended without reported usage", deployment));
                }
            };
            Ok(Finalized {
                usage,
                basis,
                evidence: None,
                derived: Vec::new(),
            })
        })
    }

    fn label(status: &assistants::Run) -> String {
        status.status.clone()
    }
}

const RUN_FIELDS: [&str; 19] = [
    "created_at",
    "started_at",
    "completed_at",
    "cancelled_at",
    "failed_at",
    "expires_at",
    "incomplete_details",
    "model",
    "instructions",
    "tools",
    "metadata",
    "temperature",
    "top_p",
    "max_prompt_tokens",
    "max_completion_tokens",
    "truncation_strategy",
    "tool_choice",
    "parallel_tool_calls",
    "response_format",
];

fn run_view(row: &AsyncJobRow, live: Option<&assistants::Run>) -> assistants::Run {
    let mut extra = Extra::new();
    match live {
        Some(run) => {
            copy_fields(&run.extra, &RUN_FIELDS, &mut extra);
            if let Some(error) = run.extra.get("last_error").filter(|e| !e.is_null()) {
                let code = error
                    .get("code")
                    .and_then(Value::as_str)
                    .map_or_else(|| "server_error".to_owned(), sanitize_status);
                extra.insert(
                    "last_error".to_owned(),
                    json!({ "code": code, "message": "the run failed" }),
                );
            }
        }
        None => {
            extra.insert("created_at".to_owned(), json!(row.created_at.as_second()));
        }
    }
    assistants::Run {
        id: row.job.to_string(),
        status: status_label(live.map(|run| run.status.as_str()), row),
        object: Some("thread.run".to_owned()),
        thread_id: meta_text(row, "thread").map(str::to_owned),
        assistant_id: meta_text(row, "assistant").map(str::to_owned),
        usage: live.map_or(Nullable::Null, |run| run.usage.clone()),
        required_action: live.map_or(Nullable::Null, |run| run.required_action.clone()),
        extra,
    }
}

const TOOL_OUTPUT_KEYS: [&str; 2] = ["tool_call_id", "output"];

fn check_tool_outputs(body: &assistants::SubmitToolOutputsRequest) -> Result<(), AppError> {
    if !body.extra.is_empty() || body.stream == Some(true) {
        return Err(invalid("the request has a field tool outputs do not take"));
    }
    let well_formed = body.tool_outputs.iter().all(|item| {
        item.as_object().is_some_and(|map| {
            map.keys()
                .all(|key| TOOL_OUTPUT_KEYS.contains(&key.as_str()))
                && map.values().all(Value::is_string)
        })
    });
    if body.tool_outputs.is_empty() || !well_formed {
        return Err(invalid(
            "tool_outputs must be a list of tool_call_id and output",
        ));
    }
    Ok(())
}

pub struct AssistantsRunsService {
    jobs: Arc<AsyncJobService>,
    endpoint: Arc<AssistantsRunsEndpoint>,
    resources: Arc<ManagedResourceService>,
    snapshot: SnapshotHandle,
    clock: Arc<dyn Clock>,
}

impl AssistantsRunsService {
    pub fn new(
        jobs: Arc<AsyncJobService>,
        endpoint: Arc<AssistantsRunsEndpoint>,
        resources: Arc<ManagedResourceService>,
        snapshot: SnapshotHandle,
        clock: Arc<dyn Clock>,
    ) -> AssistantsRunsService {
        AssistantsRunsService {
            jobs,
            endpoint,
            resources,
            snapshot,
            clock,
        }
    }

    fn bound(
        &self,
        snapshot: &Snapshot,
        deployment: &DeploymentRow,
        max_completion: Option<u64>,
        version: PriceVersion,
    ) -> (Result<UpperBound, Unboundable>, u64, u64) {
        let input = catalog_caps(snapshot, deployment, &deployment.upstream_model)
            .and_then(|caps| caps.max_input_tokens);
        let bound = match (input, max_completion) {
            (Some(input), Some(output)) => token_bound(
                snapshot,
                deployment,
                &deployment.upstream_model,
                input,
                output,
                version,
                self.clock.now(),
            ),
            (None, _) => Err(Unboundable {
                unit: "input_uncached",
                reason: "context_capacity_missing",
            }),
            (_, None) => Err(Unboundable {
                unit: "output_text",
                reason: "max_completion_tokens_missing",
            }),
        };
        (bound, input.unwrap_or(0), max_completion.unwrap_or(0))
    }

    /// Starts a run of an assistant on a thread (`POST /v1/threads/{id}/runs`).
    pub async fn create(
        &self,
        principal: &Principal,
        request_id: RequestId,
        thread_raw: &str,
        body: assistants::CreateRunRequest,
    ) -> Result<assistants::Run, AppError> {
        if body.stream == Some(true) {
            return Err(invalid("streaming runs are not supported"));
        }
        if body.thread.is_some() {
            return Err(invalid("a run is started on a thread that already exists"));
        }
        let assistant_raw = body.assistant_id.clone();
        let mut ids = vec![thread_raw.to_owned()];
        ids.extend(references(&body)?);
        let refs = self.resources.resolve_refs(&ids, principal).await?;
        let kind_of = |raw: &str| {
            let id = ManagedId::parse(raw).ok()?;
            refs.refs()
                .iter()
                .find(|found| found.id == id)
                .map(|found| found.kind.as_str())
        };
        if kind_of(thread_raw) != Some(THREAD) || kind_of(&assistant_raw) != Some(ASSISTANT) {
            return Err(AppError::NotFound);
        }
        if refs
            .refs()
            .iter()
            .any(|found| !matches!(found.kind.as_str(), THREAD | ASSISTANT | FILE))
        {
            return Err(AppError::NotFound);
        }
        let assistant = self.resources.get(&assistant_raw, principal).await?;
        let snapshot = self.snapshot.load();
        let deployment = assistant
            .placement
            .iter()
            .flat_map(|group| group_deployments(&snapshot, principal, *group))
            .find(|d| refs.allows(d.id) && self.endpoint.serves(d))
            .ok_or_else(|| {
                invalid("the thread and the assistant are not on the same deployment")
            })?;
        let provider_thread = refs
            .rewriter_for(deployment.id)
            .to_provider(thread_raw)
            .map_err(|_| AppError::NotFound)?
            .clone();
        let provider_body = rewritten(&body, &refs, deployment.id)
            .map_err(|_| invalid("a referenced resource is not on the deployment of the thread"))?;
        let version = current_price_version(&snapshot)?;
        let (bound, input, output) =
            self.bound(&snapshot, &deployment, body.max_completion_tokens, version);
        let metadata = json!({
            "thread": thread_raw,
            "assistant": assistant_raw,
            "part": 0,
            "max_completion_tokens": body.max_completion_tokens,
        });
        let admission = token_admission(bound, version, metadata, input, output);
        let created = RunCreate::Start {
            thread: provider_thread,
            body: Box::new(provider_body),
        };
        let row = self
            .jobs
            .create(
                &*self.endpoint,
                JobCreate {
                    principal,
                    request_id,
                    group: deployment.model_group_id,
                    deployment: &deployment,
                    req: &created,
                    admission,
                },
            )
            .await?;
        Ok(run_view(&row, None))
    }

    fn on_thread(row: &AsyncJobRow, thread_raw: &str) -> Result<(), AppError> {
        let recorded = meta_text(row, "thread").and_then(|raw| ManagedId::parse(raw).ok());
        let asked = ManagedId::parse(thread_raw).ok();
        if recorded.is_some() && recorded == asked {
            Ok(())
        } else {
            Err(AppError::NotFound)
        }
    }

    /// One run (`GET /v1/threads/{id}/runs/{run}`). A run that stopped for tool outputs is read
    /// from the provider again, because the calls it waits for are not kept here.
    pub async fn get(
        &self,
        principal: &Principal,
        thread_raw: &str,
        run_raw: &str,
    ) -> Result<assistants::Run, AppError> {
        let found = self.jobs.get(&*self.endpoint, run_raw, principal).await?;
        Self::on_thread(&found.row, thread_raw)?;
        let live = match found.live {
            Some(live) => Some(live),
            None if found.row.state == AsyncJobState::Finished => {
                read_back(
                    &self.jobs,
                    &*self.endpoint,
                    JobKind::AssistantsRun,
                    run_raw,
                    principal,
                )
                .await
            }
            None => None,
        };
        Ok(run_view(&found.row, live.as_ref()))
    }

    /// Asks the provider to stop a run (`POST /v1/threads/{id}/runs/{run}/cancel`).
    pub async fn cancel(
        &self,
        principal: &Principal,
        thread_raw: &str,
        run_raw: &str,
    ) -> Result<assistants::Run, AppError> {
        let seen = self.jobs.get(&*self.endpoint, run_raw, principal).await?;
        Self::on_thread(&seen.row, thread_raw)?;
        let row = self
            .jobs
            .cancel(JobKind::AssistantsRun, run_raw, principal)
            .await?;
        Ok(run_view(&row, None))
    }

    /// Answers the tool calls a run stopped for (`POST /v1/threads/{id}/runs/{run}/submit_tool_outputs`).
    /// The run's operation was settled when it stopped; the answer opens the next one, admitted
    /// like a new run, and the run goes on under the id this returns.
    pub async fn submit_tool_outputs(
        &self,
        principal: &Principal,
        request_id: RequestId,
        thread_raw: &str,
        run_raw: &str,
        body: assistants::SubmitToolOutputsRequest,
    ) -> Result<assistants::Run, AppError> {
        check_tool_outputs(&body)?;
        let (row, open) = self
            .jobs
            .opened(JobKind::AssistantsRun, run_raw, principal)
            .await?;
        Self::on_thread(&row, thread_raw)?;
        if running_states(row.state) {
            return Err(AppError::ResourceNotReady);
        }
        if row.state != AsyncJobState::Finished
            || row.provider_status.as_deref() != Some(REQUIRES_ACTION)
        {
            return Err(invalid("the run is not waiting for tool outputs"));
        }
        let run = self.resources.get(run_raw, principal).await?;
        let group = run.placement.first().copied().ok_or(AppError::NotFound)?;
        let snapshot = self.snapshot.load();
        authorize_deployment(&snapshot, principal, group, open.deployment.id)?;
        let refs = self
            .resources
            .resolve_refs(&[thread_raw.to_owned()], principal)
            .await?;
        let provider_thread = refs
            .rewriter_for(open.deployment.id)
            .to_provider(thread_raw)
            .map_err(|_| AppError::NotFound)?
            .clone();
        let version = current_price_version(&snapshot)?;
        let stopped = read_back(
            &self.jobs,
            &*self.endpoint,
            JobKind::AssistantsRun,
            run_raw,
            principal,
        )
        .await
        .ok_or(AppError::ResourceNotReady)?;
        let settled = Tokens::carried(&open.metadata).after(&stopped);
        let max_completion = open
            .metadata
            .get("max_completion_tokens")
            .and_then(Value::as_u64);
        let (bound, input, output) =
            self.bound(&snapshot, &open.deployment, max_completion, version);
        let part = open
            .metadata
            .get("part")
            .and_then(Value::as_u64)
            .and_then(|part| part.checked_add(1))
            .and_then(|part| u16::try_from(part).ok())
            .ok_or_else(|| invalid("the run has been continued too many times"))?;
        let metadata = json!({
            "thread": thread_raw,
            "assistant": meta_text(&row, "assistant"),
            "part": part,
            "max_completion_tokens": max_completion,
            "continues": run_raw,
            PRIOR_PROMPT: settled.prompt,
            PRIOR_COMPLETION: settled.completion,
        });
        let admission = JobAdmission {
            part_index: u32::from(part),
            ..token_admission(bound, version, metadata, input, output)
        };
        let created = RunCreate::Continue {
            thread: provider_thread,
            run: open.reference.clone(),
            body,
        };
        let next = self
            .jobs
            .create(
                &*self.endpoint,
                JobCreate {
                    principal,
                    request_id,
                    group,
                    deployment: &open.deployment,
                    req: &created,
                    admission,
                },
            )
            .await?;
        Ok(run_view(&next, None))
    }
}

/// A background interaction's request as the provider is to see it.
pub struct InteractionCreate {
    pub body: interactions::CreateRequest,
}

/// The provider calls of background interactions.
pub struct InteractionsBackground {
    up: Providers,
}

impl InteractionsBackground {
    pub fn new(
        registry: Arc<ProviderRegistry>,
        timeouts: Timeouts,
        budget: Duration,
    ) -> InteractionsBackground {
        InteractionsBackground {
            up: Providers {
                registry,
                timeouts,
                budget,
            },
        }
    }

    fn serves(&self, row: &DeploymentRow) -> bool {
        self.up.serves(row, |f| f.interactions.is_some())
    }
}

fn interaction_poll(response: interactions::Response) -> JobPoll<interactions::Response> {
    match response.stage() {
        InteractionStage::Active => JobPoll::Running(response),
        InteractionStage::RequiresAction | InteractionStage::Completed => {
            JobPoll::Terminal(response, JobTerminal::Completed)
        }
        InteractionStage::Failed => JobPoll::Terminal(response, JobTerminal::Failed),
        InteractionStage::Cancelled => JobPoll::Terminal(response, JobTerminal::Cancelled),
        InteractionStage::Unknown => {
            tracing::warn!(
                event = "interaction_status_unrecognised",
                status = response.status
            );
            JobPoll::Running(response)
        }
    }
}

impl JobEndpoint for InteractionsBackground {
    type Create = InteractionCreate;
    type Status = interactions::Response;
    const KIND: JobKind = JobKind::Interaction;
    const PREFIX: &'static str = "interaction";

    fn submit<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        req: &'a InteractionCreate,
    ) -> BoxFuture<'a, Result<ProviderJobRef, UpstreamError>> {
        Box::pin(async move {
            let port = self
                .up
                .port(target.deployment, |f| f.interactions.as_ref())?;
            let base = base_url(target.deployment)?;
            let view = view_of(target.deployment, &base);
            let span = tracing::info_span!("provider.interactions.create", deployment = %target.deployment.id);
            let call = self.up.call(req.body.clone(), target, &view, &span);
            port.submit(call).await
        })
    }

    fn poll<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        job: &'a ProviderJobRef,
    ) -> BoxFuture<'a, Result<JobPoll<interactions::Response>, UpstreamError>> {
        Box::pin(async move {
            let port = self
                .up
                .port(target.deployment, |f| f.interactions.as_ref())?;
            let base = base_url(target.deployment)?;
            let view = view_of(target.deployment, &base);
            Ok(match port.poll(&view, target.credentials, job).await? {
                JobPoll::Running(response) | JobPoll::Terminal(response, _) => {
                    interaction_poll(response)
                }
                JobPoll::NotFound => JobPoll::NotFound,
            })
        })
    }

    fn cancel<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        job: &'a ProviderJobRef,
    ) -> BoxFuture<'a, Result<CancelAck, UpstreamError>> {
        Box::pin(async move {
            let port = self
                .up
                .port(target.deployment, |f| f.interactions.as_ref())?;
            let base = base_url(target.deployment)?;
            let view = view_of(target.deployment, &base);
            port.cancel(&view, target.credentials, job).await
        })
    }

    fn finalize<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        job: &'a ProviderJobRef,
        status: &'a interactions::Response,
        terminal: JobTerminal,
    ) -> BoxFuture<'a, Result<Finalized, UpstreamError>> {
        Box::pin(async move {
            let deployment = target.deployment.id;
            let (usage, basis) = match (terminal, status.usage.is_some()) {
                (_, true) => {
                    let port = self
                        .up
                        .port(target.deployment, |f| f.interactions.as_ref())?;
                    let base = base_url(target.deployment)?;
                    let view = view_of(target.deployment, &base);
                    let usage = port
                        .finalize(&view, target.credentials, job, status)
                        .await?;
                    (usage, SettlementBasis::Authoritative)
                }
                (JobTerminal::Failed, false) => (Usage::default(), SettlementBasis::ProvenZero),
                (_, false) => {
                    return Err(unprovable(
                        "interaction ended without reported usage",
                        deployment,
                    ));
                }
            };
            Ok(Finalized {
                usage,
                basis,
                evidence: None,
                derived: Vec::new(),
            })
        })
    }

    fn label(status: &interactions::Response) -> String {
        status.status.clone()
    }
}

fn interaction_view(
    row: &AsyncJobRow,
    live: Option<&interactions::Response>,
) -> interactions::Response {
    interactions::Response {
        id: row.job.to_string(),
        object: Some("interaction".to_owned()),
        model: meta_text(row, "model").map(str::to_owned),
        agent: meta_text(row, "agent").map(str::to_owned),
        status: status_label(live.map(|response| response.status.as_str()), row),
        created: live.and_then(|response| response.created.clone()),
        updated: live.and_then(|response| response.updated.clone()),
        outputs: live.and_then(|response| response.outputs.clone()),
        usage: live.and_then(|response| response.usage.clone()),
        previous_interaction_id: meta_text(row, "previous").map(str::to_owned),
        extra: Extra::new(),
    }
}

pub struct InteractionsService {
    jobs: Arc<AsyncJobService>,
    endpoint: Arc<InteractionsBackground>,
    snapshot: SnapshotHandle,
    clock: Arc<dyn Clock>,
    resources: Arc<ManagedResourceService>,
}

impl InteractionsService {
    pub fn new(
        jobs: Arc<AsyncJobService>,
        endpoint: Arc<InteractionsBackground>,
        resources: Arc<ManagedResourceService>,
        snapshot: SnapshotHandle,
        clock: Arc<dyn Clock>,
    ) -> InteractionsService {
        InteractionsService {
            jobs,
            endpoint,
            snapshot,
            clock,
            resources,
        }
    }

    fn bound(
        &self,
        snapshot: &Snapshot,
        deployment: &DeploymentRow,
        model: &str,
        req: &interactions::CreateRequest,
        version: PriceVersion,
    ) -> (Result<UpperBound, Unboundable>, u64, u64) {
        let text_bytes = [
            Some(req.input.get().len()),
            req.system_instruction.as_ref().map(String::len),
            req.tools
                .as_ref()
                .and_then(|tools| serde_json::to_vec(tools).ok())
                .map(|bytes| bytes.len()),
        ]
        .into_iter()
        .flatten()
        .fold(0u64, |sum, len| {
            sum.saturating_add(u64::try_from(len).unwrap_or(u64::MAX))
        });
        let input = text_bytes.div_ceil(BYTES_PER_TOKEN_FLOOR);
        let cap = req
            .generation_config
            .as_ref()
            .and_then(|config| config.max_output_tokens)
            .or_else(|| {
                catalog_caps(snapshot, deployment, model).and_then(|caps| caps.max_output_tokens)
            });
        if req.agent.is_some() {
            let bound = deployment
                .params
                .agent_max_cost
                .map(|cost| UpperBound {
                    amount: Money::new(cost),
                    units: BTreeMap::new(),
                    price_version: version,
                })
                .ok_or(Unboundable {
                    unit: "agent_cost",
                    reason: "agent_max_cost_undeclared",
                });
            return (bound, input, cap.unwrap_or(0));
        }
        let bound = match cap {
            Some(cap) => token_bound(
                snapshot,
                deployment,
                model,
                input,
                cap,
                version,
                self.clock.now(),
            ),
            None => Err(Unboundable {
                unit: "output_text",
                reason: "max_output_tokens_missing",
            }),
        };
        (bound, input, cap.unwrap_or(0))
    }

    /// Starts a background interaction (`POST /v1beta/interactions` with `background=true`).
    pub async fn create(
        &self,
        principal: &Principal,
        request_id: RequestId,
        req: interactions::CreateRequest,
    ) -> Result<interactions::Response, AppError> {
        if req.background != Some(true) || req.stream == Some(true) {
            return Err(invalid("a background interaction does not stream"));
        }
        reject_interaction_pointers(&req).map_err(|reason| AppError::InvalidRequest { reason })?;
        let name = match (&req.model, &req.agent) {
            (Some(name), None) | (None, Some(name)) => name.clone(),
            _ => return Err(invalid("exactly one of model and agent is required")),
        };
        let previous = match &req.previous_interaction_id {
            Some(raw) => Some(self.previous(principal, raw).await?),
            None => None,
        };
        let snapshot = self.snapshot.load();
        let (group, captured) = resolve_group(&snapshot, principal, &name)?;
        let candidates = group_deployments(&snapshot, principal, group);
        let deployment = match &previous {
            Some((_, open)) => candidates
                .into_iter()
                .find(|d| d.id == open.deployment.id)
                .ok_or(AppError::NotFound)?,
            None => candidates
                .into_iter()
                .find(|d| self.endpoint.serves(d))
                .ok_or(AppError::ModelNotFound)?,
        };
        let upstream_model = upstream_model_of(&deployment, captured.as_deref()).into_owned();
        let version = current_price_version(&snapshot)?;
        let (bound, input, output) =
            self.bound(&snapshot, &deployment, &upstream_model, &req, version);
        let mut provider = req.clone();
        if req.model.is_some() {
            provider.model = Some(upstream_model.clone());
        } else {
            provider.agent = Some(upstream_model.clone());
        }
        provider.previous_interaction_id = previous
            .as_ref()
            .map(|(_, open)| open.reference.expose().to_owned());
        provider.store = Some(true);
        let metadata = json!({
            "model": req.model,
            "agent": req.agent,
            "previous": req.previous_interaction_id,
        });
        let admission = token_admission(bound, version, metadata, input, output);
        let created = InteractionCreate { body: provider };
        let row = self
            .jobs
            .create(
                &*self.endpoint,
                JobCreate {
                    principal,
                    request_id,
                    group,
                    deployment: &deployment,
                    req: &created,
                    admission,
                },
            )
            .await?;
        Ok(interaction_view(&row, None))
    }

    async fn previous(
        &self,
        principal: &Principal,
        raw: &str,
    ) -> Result<(AsyncJobRow, super::async_jobs::OpenJob), AppError> {
        let (row, open) = self
            .jobs
            .opened(JobKind::Interaction, raw, principal)
            .await?;
        if row.state != AsyncJobState::Finished {
            return Err(AppError::ResourceNotReady);
        }
        let resource = self.resources.get(raw, principal).await?;
        let group: ModelGroupId = resource
            .placement
            .first()
            .copied()
            .ok_or(AppError::NotFound)?;
        authorize_deployment(&self.snapshot.load(), principal, group, open.deployment.id)?;
        Ok((row, open))
    }

    /// One interaction (`GET /v1beta/interactions/{id}`); it settles nothing.
    pub async fn get(
        &self,
        principal: &Principal,
        raw: &str,
    ) -> Result<interactions::Response, AppError> {
        let found = self.jobs.get(&*self.endpoint, raw, principal).await?;
        let live = match found.live {
            Some(live) => Some(live),
            None if found.row.state == AsyncJobState::Finished => {
                read_back(
                    &self.jobs,
                    &*self.endpoint,
                    JobKind::Interaction,
                    raw,
                    principal,
                )
                .await
            }
            None => None,
        };
        Ok(interaction_view(&found.row, live.as_ref()))
    }

    /// Asks the provider to stop an interaction (`POST /v1beta/interactions/{id}/cancel`).
    pub async fn cancel(
        &self,
        principal: &Principal,
        raw: &str,
    ) -> Result<interactions::Response, AppError> {
        let row = self
            .jobs
            .cancel(JobKind::Interaction, raw, principal)
            .await?;
        Ok(interaction_view(&row, None))
    }

    /// Deletes an interaction that is over, at the provider and here
    /// (`DELETE /v1beta/interactions/{id}`); it settles nothing.
    pub async fn delete(&self, principal: &Principal, raw: &str) -> Result<(), AppError> {
        let (row, open) = self
            .jobs
            .opened(JobKind::Interaction, raw, principal)
            .await?;
        if running_states(row.state) {
            return Err(AppError::ResourceNotReady);
        }
        let port = self
            .endpoint
            .up
            .port(&open.deployment, |f| f.interactions.as_ref())
            .map_err(AppError::Upstream)?;
        let base = base_url(&open.deployment).map_err(AppError::Upstream)?;
        let view = view_of(&open.deployment, &base);
        port.delete(&view, &open.credentials, &open.reference)
            .await
            .map_err(AppError::Upstream)?;
        self.jobs.delete(JobKind::Interaction, raw, principal).await
    }
}
