//! Fine-tuning jobs (design §8.18.3 D): creation priced from the training file and the epochs the
//! job may run, and the provider calls of a fine-tuning job.
//!
//! The files are the caller's own managed files. The provider is sent its own ids of them on the
//! deployment that holds both, never the ids the client wrote, and a request field the gateway
//! does not know is refused rather than forwarded.

use std::collections::BTreeMap;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use litellm_domain::billing::SettlementBasis;
use litellm_domain::jobs::billing::{partial_training_tokens, training_tokens_bound};
use litellm_domain::jobs::{JobKind, JobTerminal};
use litellm_domain::money::Quantity;
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_domain::state::async_job::AsyncJobState;
use litellm_domain::usage::{ServiceUnit, Usage, UsageSource};
use litellm_ports::async_jobs::AsyncJobRow;
use litellm_ports::clock::Clock;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Call, CancelAck, JobPoll, ProviderId, ProviderJobRef, ProviderRegistry, ProviderResourceRef,
    TrainingReport, UpstreamError, upstream_model_of,
};
use litellm_protocol::{Extra, Nullable, fine_tuning};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use super::async_jobs::{
    AsyncJobService, DerivedSpec, Finalized, JobAdmission, JobCreate, JobEndpoint, JobTarget,
    current_price_version, resolve_group, sanitize_status, service_bound,
};
use crate::auth::Principal;
use crate::config::SnapshotHandle;
use crate::error::{AppError, bounded_count};
use crate::resources::ManagedResourceService;
use crate::resources::files::{base_url, gateway_fault, view_of};
use crate::router::group_deployments;

const FILE_PURPOSE: &str = "fine-tune";
const MODEL_KIND: &str = "fine_tuned_model";
const SUFFIX_MAX: usize = 64;
const LIST_MAX: u32 = 100;
const SUPPORTED_METHODS: [&str; 2] = ["supervised", "dpo"];
const HYPERPARAMETERS: [&str; 4] = ["batch_size", "learning_rate_multiplier", "n_epochs", "beta"];

/// The provider calls of fine-tuning jobs.
pub struct FineTuningEndpoint {
    providers: Arc<ProviderRegistry>,
    timeouts: Timeouts,
    budget: Duration,
}

impl FineTuningEndpoint {
    pub fn new(
        providers: Arc<ProviderRegistry>,
        timeouts: Timeouts,
        budget: Duration,
    ) -> FineTuningEndpoint {
        FineTuningEndpoint {
            providers,
            timeouts,
            budget,
        }
    }

    fn port(
        &self,
        row: &DeploymentRow,
    ) -> Option<Arc<dyn litellm_ports::provider::FineTuningProvider>> {
        self.providers
            .get(&ProviderId(row.provider.clone()))
            .and_then(|ports| ports.families.fine_tuning.clone())
    }

    fn refuse<T>() -> Result<T, UpstreamError> {
        Err(gateway_fault(UpstreamErrorClass::BadRequest))
    }
}

/// What the creation recorded that the end of the job is settled by.
struct Facts {
    bound_tokens: u64,
    epochs: u64,
}

impl Facts {
    fn of(metadata: &Value) -> Option<Facts> {
        Some(Facts {
            bound_tokens: metadata.get("training_tokens_bound")?.as_u64()?,
            epochs: metadata.get("n_epochs")?.as_u64()?,
        })
    }
}

fn trained(tokens: u64) -> Usage {
    Usage {
        service: BTreeMap::from([(ServiceUnit::TrainingTokens, Quantity::from_u64(tokens))]),
        usage_source: UsageSource::Upstream,
        ..Usage::estimated()
    }
}

/// How the end of a job settles, from what the provider can prove of its training. Nothing is
/// ever settled at zero unless the provider proves no training took place, and a job whose
/// training cannot be established stays unsettled.
fn settlement(
    terminal: JobTerminal,
    report: TrainingReport,
    metadata: &Value,
) -> Option<(Usage, SettlementBasis, Option<Value>)> {
    match (terminal, report) {
        (_, TrainingReport::Tokens(tokens)) => {
            Some((trained(tokens), SettlementBasis::Authoritative, None))
        }
        (JobTerminal::Completed, _) | (_, TrainingReport::Unreported) => None,
        (_, TrainingReport::NotStarted) => {
            Some((Usage::default(), SettlementBasis::ProvenZero, None))
        }
        (_, TrainingReport::Epochs { completed }) => {
            let facts = Facts::of(metadata)?;
            let tokens = partial_training_tokens(facts.bound_tokens, completed, facts.epochs)?;
            let evidence = json!({
                "source": "epoch_fraction",
                "completed_epochs": completed,
                "total_epochs": facts.epochs,
                "bound_tokens": facts.bound_tokens,
            });
            Some((
                trained(tokens),
                SettlementBasis::PartialEvidence,
                Some(evidence),
            ))
        }
    }
}

impl JobEndpoint for FineTuningEndpoint {
    type Create = fine_tuning::CreateRequest;
    type Status = fine_tuning::FineTuningJob;
    const KIND: JobKind = JobKind::FineTune;
    const PREFIX: &'static str = "ftjob";

    fn submit<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        req: &'a fine_tuning::CreateRequest,
    ) -> BoxFuture<'a, Result<ProviderJobRef, UpstreamError>> {
        Box::pin(async move {
            let Some(port) = self.port(target.deployment) else {
                return Self::refuse();
            };
            let base = base_url(target.deployment)?;
            let view = view_of(target.deployment, &base);
            let span = tracing::info_span!(
                "provider.fine_tuning.create",
                deployment = %target.deployment.id
            );
            port.submit(Call {
                request: req.clone(),
                deployment: &view,
                credentials: target.credentials,
                timeouts: self.timeouts,
                request_budget: Instant::now() + self.budget,
                cancel: CancellationToken::new(),
                span: &span,
                attempt_index: 0,
                session_id: None,
                client_headers: litellm_ports::provider::ClientHeaders::default(),
            })
            .await
        })
    }

    fn poll<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        job: &'a ProviderJobRef,
    ) -> BoxFuture<'a, Result<JobPoll<fine_tuning::FineTuningJob>, UpstreamError>> {
        Box::pin(async move {
            let Some(port) = self.port(target.deployment) else {
                return Self::refuse();
            };
            let base = base_url(target.deployment)?;
            let view = view_of(target.deployment, &base);
            port.poll(&view, target.credentials, job).await
        })
    }

    fn cancel<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        job: &'a ProviderJobRef,
    ) -> BoxFuture<'a, Result<CancelAck, UpstreamError>> {
        Box::pin(async move {
            let Some(port) = self.port(target.deployment) else {
                return Self::refuse();
            };
            let base = base_url(target.deployment)?;
            let view = view_of(target.deployment, &base);
            port.cancel(&view, target.credentials, job).await
        })
    }

    fn finalize<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        job: &'a ProviderJobRef,
        status: &'a fine_tuning::FineTuningJob,
        terminal: JobTerminal,
    ) -> BoxFuture<'a, Result<Finalized, UpstreamError>> {
        Box::pin(async move {
            let Some(port) = self.port(target.deployment) else {
                return Self::refuse();
            };
            let base = base_url(target.deployment)?;
            let view = view_of(target.deployment, &base);
            let report = port
                .finalize(&view, target.credentials, job, status)
                .await?;
            let Some((usage, basis, evidence)) = settlement(terminal, report, target.metadata)
            else {
                tracing::warn!(
                    event = "fine_tune_training_unprovable",
                    deployment = %target.deployment.id,
                    ?terminal,
                    ?report
                );
                return Err(gateway_fault(UpstreamErrorClass::Server));
            };
            let derived = match (terminal, status.fine_tuned_model.value()) {
                (JobTerminal::Completed, Some(name)) => vec![DerivedSpec {
                    kind: MODEL_KIND,
                    prefix: "ftmodel",
                    provider_ref: ProviderResourceRef::new(name.as_str()),
                    metadata: json!({ "fine_tuned_model": name }),
                    bytes: None,
                }],
                _ => Vec::new(),
            };
            Ok(Finalized {
                usage,
                basis,
                evidence,
                derived,
                charge: None,
            })
        })
    }

    fn label(status: &fine_tuning::FineTuningJob) -> String {
        status.status.clone()
    }
}

/// Settings of the fine-tuning service.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FineTuningConfig {
    /// The most epochs a job may run, and what `auto` is bounded by.
    pub max_epochs: u64,
    /// The fewest bytes one training token can stand for.
    pub min_bytes_per_token: NonZeroU64,
}

impl Default for FineTuningConfig {
    fn default() -> FineTuningConfig {
        FineTuningConfig {
            max_epochs: 50,
            min_bytes_per_token: NonZeroU64::MIN,
        }
    }
}

pub struct FineTuningService {
    jobs: Arc<AsyncJobService>,
    endpoint: Arc<FineTuningEndpoint>,
    resources: Arc<ManagedResourceService>,
    snapshot: SnapshotHandle,
    clock: Arc<dyn Clock>,
    cfg: FineTuningConfig,
}

fn invalid(reason: &str) -> AppError {
    AppError::InvalidRequest {
        reason: reason.to_owned(),
    }
}

fn epochs_of(value: Option<&Value>, max: u64) -> Result<Option<u64>, AppError> {
    match value {
        None => Ok(None),
        Some(Value::String(text)) if text == "auto" => Ok(None),
        Some(Value::Number(n)) => n
            .as_u64()
            .filter(|n| (1..=max).contains(n))
            .map(Some)
            .ok_or_else(|| invalid("n_epochs is out of range")),
        Some(_) => Err(invalid("n_epochs must be a number or auto")),
    }
}

fn hyper_epochs(hyper: &Value, max: u64) -> Result<Option<u64>, AppError> {
    let map = hyper
        .as_object()
        .ok_or_else(|| invalid("hyperparameters must be an object"))?;
    if map
        .keys()
        .any(|key| !HYPERPARAMETERS.contains(&key.as_str()))
    {
        return Err(invalid("a hyperparameter is not allowed"));
    }
    epochs_of(map.get("n_epochs"), max)
}

fn method_epochs(method: &Value, max: u64) -> Result<Option<u64>, AppError> {
    let map = method
        .as_object()
        .ok_or_else(|| invalid("method must be an object"))?;
    let kind = map
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid("method.type is required"))?;
    if !SUPPORTED_METHODS.contains(&kind) {
        return Err(invalid("this fine-tuning method is not supported"));
    }
    if map.keys().any(|key| key != "type" && key != kind) {
        return Err(invalid("method has a field that is not allowed"));
    }
    let Some(inner) = map.get(kind) else {
        return Ok(None);
    };
    let inner = inner
        .as_object()
        .ok_or_else(|| invalid("method settings must be an object"))?;
    if inner.keys().any(|key| key != "hyperparameters") {
        return Err(invalid("method settings have a field that is not allowed"));
    }
    inner
        .get("hyperparameters")
        .map_or(Ok(None), |hyper| hyper_epochs(hyper, max))
}

impl FineTuningService {
    pub fn new(
        jobs: Arc<AsyncJobService>,
        endpoint: Arc<FineTuningEndpoint>,
        resources: Arc<ManagedResourceService>,
        snapshot: SnapshotHandle,
        clock: Arc<dyn Clock>,
        cfg: FineTuningConfig,
    ) -> FineTuningService {
        FineTuningService {
            jobs,
            endpoint,
            resources,
            snapshot,
            clock,
            cfg,
        }
    }

    /// The epochs a request lets the job run (its own, else the configured ceiling), after the
    /// request was checked against the allow-list.
    fn checked(&self, req: &fine_tuning::CreateRequest) -> Result<u64, AppError> {
        if !req.extra.is_empty() || req.integrations.is_some() {
            return Err(invalid("the request has a field fine-tuning does not take"));
        }
        if req.model.is_empty() {
            return Err(invalid("model is required"));
        }
        if let Some(suffix) = &req.suffix
            && (suffix.is_empty()
                || suffix.len() > SUFFIX_MAX
                || !suffix
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-'))
        {
            return Err(invalid("suffix is not allowed"));
        }
        if req.metadata.as_ref().is_some_and(|m| !m.is_object()) {
            return Err(invalid("metadata must be an object"));
        }
        let max = self.cfg.max_epochs;
        match (&req.hyperparameters, &req.method) {
            (Some(_), Some(_)) => Err(invalid(
                "hyperparameters and method cannot be given together",
            )),
            (Some(hyper), None) => Ok(hyper_epochs(hyper, max)?.unwrap_or(max)),
            (None, Some(method)) => Ok(method_epochs(method, max)?.unwrap_or(max)),
            (None, None) => Ok(max),
        }
    }

    /// Creates a job (`POST /v1/fine_tuning/jobs`).
    pub async fn create(
        &self,
        principal: &Principal,
        request_id: litellm_domain::ids::RequestId,
        req: fine_tuning::CreateRequest,
    ) -> Result<fine_tuning::FineTuningJob, AppError> {
        let epochs = self.checked(&req)?;
        let snapshot = self.snapshot.load();
        let (group, captured) = resolve_group(&snapshot, principal, &req.model)?;
        let mut raw = vec![req.training_file.clone()];
        raw.extend(req.validation_file.clone());
        let refs = self.resources.resolve_refs(&raw, principal).await?;
        let mut rows = Vec::with_capacity(raw.len());
        for id in &raw {
            let row = self.resources.get(id, principal).await?;
            if row.kind != "file" {
                return Err(AppError::NotFound);
            }
            if row.purpose.as_deref() != Some(FILE_PURPOSE) {
                return Err(invalid("the file was not uploaded for fine-tuning"));
            }
            rows.push(row);
        }
        let candidates = group_deployments(&snapshot, principal, group);
        if candidates.is_empty() {
            return Err(AppError::ModelNotFound);
        }
        let deployment = candidates
            .iter()
            .find(|d| refs.allows(d.id) && self.endpoint.port(d).is_some())
            .cloned()
            .ok_or_else(|| invalid("no deployment holds the files for fine-tuning"))?;
        let rewriter = refs.rewriter_for(deployment.id);
        let provider_id = |id: &str| -> Result<String, AppError> {
            rewriter
                .to_provider(id)
                .map(|p| p.expose().to_owned())
                .map_err(|_| invalid("no deployment holds the files for fine-tuning"))
        };
        let model = upstream_model_of(&deployment, captured.as_deref()).into_owned();
        let provider_request = fine_tuning::CreateRequest {
            model: model.clone(),
            training_file: provider_id(&req.training_file)?,
            validation_file: req
                .validation_file
                .as_deref()
                .map(provider_id)
                .transpose()?,
            hyperparameters: req.hyperparameters.clone(),
            method: req.method.clone(),
            suffix: req.suffix.clone(),
            seed: req.seed,
            integrations: None,
            metadata: req.metadata.clone(),
            extra: Extra::new(),
        };
        let version = current_price_version(&snapshot)?;
        let tokens = rows
            .first()
            .and_then(|file| file.bytes)
            .and_then(|bytes| training_tokens_bound(bytes, self.cfg.min_bytes_per_token, epochs));
        let priced_at = self.clock.now();
        let bound = match tokens {
            Some(tokens) => service_bound(
                &snapshot,
                &deployment,
                &model,
                BTreeMap::from([(ServiceUnit::TrainingTokens, Quantity::from_u64(tokens))]),
                version,
                priced_at,
            ),
            None => Err(litellm_domain::cost::bound::Unboundable {
                unit: "training_tokens",
                reason: "missing_input",
            }),
        };
        let metadata = json!({
            "model": req.model,
            "training_file": req.training_file,
            "validation_file": req.validation_file,
            "n_epochs": epochs,
            "training_tokens_bound": tokens,
            "suffix": req.suffix,
            "seed": req.seed,
            "metadata": req.metadata,
        });
        let admission = JobAdmission::for_service(bound, (version, priced_at), metadata);
        let job = self
            .jobs
            .create(
                &*self.endpoint,
                JobCreate {
                    principal,
                    request_id,
                    group,
                    deployment: &deployment,
                    req: &provider_request,
                    admission,
                },
            )
            .await?;
        self.view(principal, &job, None).await
    }

    /// One job (`GET /v1/fine_tuning/jobs/{id}`).
    pub async fn get(
        &self,
        principal: &Principal,
        raw: &str,
    ) -> Result<fine_tuning::FineTuningJob, AppError> {
        let found = self.jobs.get(&*self.endpoint, raw, principal).await?;
        self.view(principal, &found.row, found.live.as_ref()).await
    }

    /// The caller's jobs (`GET /v1/fine_tuning/jobs`).
    pub async fn list(
        &self,
        principal: &Principal,
        after: Option<&str>,
        limit: Option<u32>,
    ) -> Result<fine_tuning::FineTuningJobPage, AppError> {
        let limit = bounded_count(limit, 20, LIST_MAX, "limit")?;
        let rows = self
            .resources
            .list(
                principal,
                JobKind::FineTune.name(),
                after,
                limit.saturating_add(1),
            )
            .await?;
        let take = usize::try_from(limit).unwrap_or(usize::MAX);
        let has_more = rows.len() > take;
        let mut data = Vec::new();
        for row in rows.iter().take(take) {
            data.push(self.get(principal, row.id.as_str()).await?);
        }
        Ok(fine_tuning::FineTuningJobPage {
            object: Some("list".to_owned()),
            first_id: data
                .first()
                .map_or(Nullable::Null, |j| Nullable::Value(j.id.clone())),
            last_id: data
                .last()
                .map_or(Nullable::Null, |j| Nullable::Value(j.id.clone())),
            data,
            has_more: Some(has_more),
            extra: Extra::new(),
        })
    }

    /// Records the cancel and answers `cancelling` at once
    /// (`POST /v1/fine_tuning/jobs/{id}/cancel`).
    pub async fn cancel(
        &self,
        principal: &Principal,
        raw: &str,
    ) -> Result<fine_tuning::FineTuningJob, AppError> {
        let row = self.jobs.cancel(JobKind::FineTune, raw, principal).await?;
        self.view(principal, &row, None).await
    }

    /// The job as the client sees it, built from the gateway's rows: the ids are the gateway's.
    async fn view(
        &self,
        principal: &Principal,
        row: &AsyncJobRow,
        live: Option<&fine_tuning::FineTuningJob>,
    ) -> Result<fine_tuning::FineTuningJob, AppError> {
        let resource = self.resources.get(row.job.as_str(), principal).await?;
        let children = self
            .resources
            .list_children(principal, &row.job, None, LIST_MAX)
            .await?;
        let model = children
            .iter()
            .find(|child| child.kind == MODEL_KIND)
            .and_then(|child| child.metadata.get("fine_tuned_model"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        let text = |key: &str| {
            resource
                .metadata
                .get(key)
                .and_then(Value::as_str)
                .map(str::to_owned)
        };
        let status = match live {
            Some(live) => sanitize_status(&live.status),
            None if row.state == AsyncJobState::Cancelling => "cancelling".to_owned(),
            None => row
                .provider_status
                .clone()
                .unwrap_or_else(|| "running".to_owned()),
        };
        let mut extra = Extra::new();
        extra.insert("created_at".to_owned(), json!(row.created_at.as_second()));
        if let Some(metadata) = resource.metadata.get("metadata").filter(|m| !m.is_null()) {
            extra.insert("metadata".to_owned(), metadata.clone());
        }
        if let Some(error) = &row.last_error {
            extra.insert("last_error".to_owned(), json!(error));
        }
        Ok(fine_tuning::FineTuningJob {
            id: row.job.to_string(),
            status,
            object: Some("fine_tuning.job".to_owned()),
            model: text("model"),
            training_file: text("training_file"),
            validation_file: text("validation_file").map_or(Nullable::Null, Nullable::Value),
            fine_tuned_model: model.map_or(Nullable::Null, Nullable::Value),
            trained_tokens: live
                .and_then(|j| j.trained_tokens.value().copied())
                .map_or(Nullable::Null, Nullable::Value),
            extra,
        })
    }
}
