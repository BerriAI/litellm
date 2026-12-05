//! Batches the provider executes (design §8.18.3 D, §8.18.6.4): creation priced from the bounds
//! stored with the input file, the queued-token quota, and the provider calls of a batch job.
//!
//! The input file is the caller's own managed file. The provider is sent its own id of that file
//! on the deployment that holds it, never the id the client wrote, and a request field the
//! gateway does not know is refused rather than forwarded.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::admission::scopes::enqueued_quotas;
use litellm_domain::billing::SettlementBasis;
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{
    BoundInputs, Unboundable, UpperBound, priced_upper_bound, token_bound_usage,
};
use litellm_domain::cost::meter::Meter;
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{ModelGroupId, RequestId};
use litellm_domain::jobs::bounds::{BatchEndpoint, GroupBound, MAX_BATCH_LINES, bounds_digest};
use litellm_domain::jobs::{JobKind, JobTerminal};
use litellm_domain::money::{Money, Quantity};
use litellm_domain::ratelimit::InputTokens;
use litellm_domain::router::Timeouts;
use litellm_domain::state::async_job::AsyncJobState;
use litellm_domain::usage::{ServiceTier, Usage, UsageSource};
use litellm_ports::async_jobs::AsyncJobRow;
use litellm_ports::billing::{AdmitEffect, EnqueuedQuota};
use litellm_ports::clock::Clock;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Call, CancelAck, JobPoll, ProviderId, ProviderJobRef, ProviderRegistry, ProviderResourceRef,
    UpstreamError,
};
use litellm_ports::resources::{ResourceRepo, ResourceRow};
use litellm_protocol::{Extra, Nullable, batches};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use super::async_jobs::{
    AsyncJobService, DerivedSpec, Finalized, JobAdmission, JobCharge, JobCreate, JobEndpoint,
    JobTarget, sanitize_status,
};
use super::executed_batch::{ExecutedBatchRunner, ExecutedCreate, recorded_counts};
use crate::auth::{AuthError, Principal};
use crate::catalog::lookup;
use crate::config::SnapshotHandle;
use crate::error::AppError;
use crate::resources::files::{base_url, gateway_fault, view_of};
use crate::resources::{ManagedResourceService, ResourceRefSet, store_error};
use crate::router::group_deployments;
use litellm_domain::router::UpstreamErrorClass;

const COMPLETION_WINDOW: &str = "24h";
const MIN_LINE_BYTES: u64 = 64;
pub(crate) const OUTPUT_ROLE: &str = "output";
pub(crate) const ERROR_ROLE: &str = "error";
const LIST_MAX: u32 = 100;

/// The batch request after the gateway checked it, as the provider is to see it.
pub struct BatchCreate {
    input_file: ProviderResourceRef,
    endpoint: &'static str,
    metadata: Option<Value>,
    /// The lines the gateway kept for an upstream that takes its requests inline.
    stored: Option<Vec<u8>>,
}

/// The provider calls of batch jobs.
pub struct BatchesEndpoint {
    providers: Arc<ProviderRegistry>,
    timeouts: Timeouts,
    budget: Duration,
}

impl BatchesEndpoint {
    pub fn new(
        providers: Arc<ProviderRegistry>,
        timeouts: Timeouts,
        budget: Duration,
    ) -> BatchesEndpoint {
        BatchesEndpoint {
            providers,
            timeouts,
            budget,
        }
    }

    fn port(
        &self,
        row: &DeploymentRow,
    ) -> Option<Arc<dyn litellm_ports::provider::BatchesProvider>> {
        self.providers
            .get(&ProviderId(row.provider.clone()))
            .and_then(|ports| ports.families.batches.clone())
    }

    fn takes_stored_lines(&self, row: &DeploymentRow) -> bool {
        self.port(row).is_some_and(|port| port.takes_stored_lines())
    }

    fn refuse<T>() -> Result<T, UpstreamError> {
        Err(gateway_fault(UpstreamErrorClass::BadRequest))
    }
}

pub(crate) fn file_spec(id: &str, role: &'static str) -> DerivedSpec {
    DerivedSpec {
        kind: "file",
        prefix: "file",
        provider_ref: ProviderResourceRef::new(id),
        metadata: json!({ "role": role, "purpose": "batch_output" }),
        bytes: None,
    }
}

/// The admission effect that reserves `tokens` of the enqueued-token quotas of the caller's key
/// and team; `None` when no quota is set. Every batch, created through the batches endpoint or
/// announced by a passthrough, is admitted through it.
pub(crate) fn reserve_enqueued(
    facts: &litellm_domain::admission::scopes::PrincipalFacts,
    tokens: u64,
) -> Option<AdmitEffect> {
    let quotas: Vec<EnqueuedQuota> = enqueued_quotas(facts)
        .into_iter()
        .map(|(scope, cap)| EnqueuedQuota { scope, cap })
        .collect();
    (!quotas.is_empty()).then_some(AdmitEffect::ReserveEnqueued { quotas, tokens })
}

impl JobEndpoint for BatchesEndpoint {
    type Create = BatchCreate;
    type Status = batches::Batch;
    const KIND: JobKind = JobKind::Batch;
    const PREFIX: &'static str = "batch";

    fn submit<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        req: &'a BatchCreate,
    ) -> BoxFuture<'a, Result<ProviderJobRef, UpstreamError>> {
        Box::pin(async move {
            let Some(port) = self.port(target.deployment) else {
                return Self::refuse();
            };
            let base = base_url(target.deployment)?;
            let view = view_of(target.deployment, &base);
            let span =
                tracing::info_span!("provider.batches.create", deployment = %target.deployment.id);
            let request = batches::CreateRequest {
                input_file_id: req.input_file.expose().to_owned(),
                endpoint: req.endpoint.to_owned(),
                completion_window: COMPLETION_WINDOW.to_owned(),
                metadata: req.metadata.clone(),
                output_expires_after: None,
                extra: Extra::new(),
            };
            let call = Call {
                request,
                deployment: &view,
                credentials: target.credentials,
                timeouts: self.timeouts,
                request_budget: Instant::now() + self.budget,
                cancel: CancellationToken::new(),
                span: &span,
                attempt_index: 0,
                session_id: None,
                client_headers: litellm_ports::provider::ClientHeaders::default(),
            };
            match &req.stored {
                Some(lines) => port.submit_stored(call, lines).await,
                None => port.submit(call).await,
            }
        })
    }

    fn poll<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        job: &'a ProviderJobRef,
    ) -> BoxFuture<'a, Result<JobPoll<batches::Batch>, UpstreamError>> {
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
        status: &'a batches::Batch,
        terminal: JobTerminal,
    ) -> BoxFuture<'a, Result<Finalized, UpstreamError>> {
        Box::pin(async move {
            let output = status.output_file_id.value();
            let error = status.error_file_id.value();
            let derived: Vec<DerivedSpec> = output
                .map(|id| file_spec(id, OUTPUT_ROLE))
                .into_iter()
                .chain(error.map(|id| file_spec(id, ERROR_ROLE)))
                .collect();
            if terminal == JobTerminal::Failed && output.is_none() {
                return Ok(Finalized {
                    usage: Usage::default(),
                    basis: SettlementBasis::ProvenZero,
                    evidence: None,
                    derived,
                    charge: None,
                });
            }
            let Some(port) = self.port(target.deployment) else {
                return Self::refuse();
            };
            let base = base_url(target.deployment)?;
            let view = view_of(target.deployment, &base);
            let usage = port
                .finalize(&view, target.credentials, job, status)
                .await?;
            // An answered row whose usage the adapter could not read settles the batch at its
            // admitted bound, never at the partial sum of the rows it could read.
            let unreadable = usage.usage_source == UsageSource::Estimated;
            if unreadable {
                tracing::warn!(event = "batch_usage_unreadable_settles_at_bound",
                    deployment = %target.deployment.id);
            }
            Ok(Finalized {
                usage: Usage {
                    service_tier: ServiceTier::Batch,
                    ..usage
                },
                basis: SettlementBasis::Authoritative,
                evidence: unreadable.then(|| json!({ "source": "batch_usage_unreadable" })),
                derived,
                charge: unreadable.then_some(JobCharge::Reserved),
            })
        })
    }

    fn label(status: &batches::Batch) -> String {
        status.status.clone()
    }
}

/// Settings of the batch service.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchesConfig {
    /// The fewest bytes one line of an input file can have, which bounds the lines of a file
    /// that has no stored bounds.
    pub min_line_bytes: u64,
}

impl Default for BatchesConfig {
    fn default() -> BatchesConfig {
        BatchesConfig {
            min_line_bytes: MIN_LINE_BYTES,
        }
    }
}

/// What a batch is priced and limited by.
struct Plan {
    bound: UpperBound,
    unboundable: Option<Unboundable>,
    input: u64,
    output: u64,
    fallback: BTreeSet<Meter>,
}

pub struct BatchesService {
    jobs: Arc<AsyncJobService>,
    endpoint: Arc<BatchesEndpoint>,
    resources: Arc<ManagedResourceService>,
    files: Arc<dyn ResourceRepo>,
    snapshot: SnapshotHandle,
    clock: Arc<dyn Clock>,
    cfg: BatchesConfig,
    executed: Option<Arc<ExecutedBatchRunner>>,
}

fn invalid(reason: &str) -> AppError {
    AppError::InvalidRequest {
        reason: reason.to_owned(),
    }
}

fn price_version(snapshot: &crate::config::Snapshot) -> Result<PriceVersion, AppError> {
    let catalog = snapshot
        .global
        .active_catalog
        .as_ref()
        .ok_or(AppError::Admission(
            crate::admission::AdmissionFailure::NotReady,
        ))?;
    Ok(PriceVersion {
        catalog: catalog.id,
        overrides: OverridesRevision(snapshot.global.overrides_revision),
    })
}

impl BatchesService {
    pub fn new(
        jobs: Arc<AsyncJobService>,
        endpoint: Arc<BatchesEndpoint>,
        resources: Arc<ManagedResourceService>,
        files: Arc<dyn ResourceRepo>,
        snapshot: SnapshotHandle,
        clock: Arc<dyn Clock>,
        cfg: BatchesConfig,
    ) -> BatchesService {
        BatchesService {
            jobs,
            endpoint,
            resources,
            files,
            snapshot,
            clock,
            cfg,
            executed: None,
        }
    }

    /// Lets the gateway run the batches that no deployment holding the input file runs itself.
    pub fn with_executed(self, executed: Arc<ExecutedBatchRunner>) -> BatchesService {
        BatchesService {
            executed: Some(executed),
            ..self
        }
    }

    /// Creates a batch (`POST /v1/batches`). `provider` (`POST /{provider}/v1/batches`) narrows
    /// the deployments that may run it to those of that provider; the gateway then never runs it
    /// itself.
    pub async fn create(
        &self,
        principal: &Principal,
        request_id: RequestId,
        req: batches::CreateRequest,
        provider: Option<&str>,
    ) -> Result<batches::Batch, AppError> {
        let endpoint = BatchEndpoint::from_url(&req.endpoint)
            .ok_or_else(|| invalid("the endpoint is not one a batch serves"))?;
        if req.completion_window != COMPLETION_WINDOW {
            return Err(invalid("completion_window must be 24h"));
        }
        if !req.extra.is_empty() || req.output_expires_after.is_some() {
            return Err(invalid("the request has a field a batch does not take"));
        }
        let refs = self
            .resources
            .resolve_refs(std::slice::from_ref(&req.input_file_id), principal)
            .await?;
        let file = refs
            .refs()
            .first()
            .filter(|found| found.kind == "file")
            .ok_or(AppError::NotFound)?;
        let row = self.resources.get(&req.input_file_id, principal).await?;
        if row.purpose.as_deref() != Some("batch") {
            return Err(invalid("the input file was not uploaded for batches"));
        }
        let bounds = self.files.bounds_of(&file.id).await.map_err(store_error)?;
        if bounds.iter().any(|bound| bound.endpoint != endpoint) {
            return Err(invalid("the input file has lines for another endpoint"));
        }
        let snapshot = self.snapshot.load();
        let groups: Vec<ModelGroupId> = if bounds.is_empty() {
            row.placement.clone()
        } else {
            bounds.iter().map(|bound| bound.model_group).collect()
        };
        let mut candidates: Vec<DeploymentRow> = Vec::new();
        for group in &groups {
            let rows = group_deployments(&snapshot, principal, *group);
            if rows.is_empty() {
                return Err(AppError::Auth(AuthError::Forbidden));
            }
            candidates.extend(rows);
        }
        let Some(deployment) = candidates
            .iter()
            .find(|d| {
                refs.allows(d.id)
                    && self.endpoint.port(d).is_some()
                    && provider.is_none_or(|named| d.provider == named)
            })
            .cloned()
        else {
            if provider.is_some() {
                return Err(invalid(
                    "no deployment of the named provider holds the input file for batches",
                ));
            }
            return self
                .create_executed(principal, request_id, &req, endpoint, &row, &refs)
                .await;
        };
        let provider_file = refs
            .rewriter_for(deployment.id)
            .to_provider(&req.input_file_id)
            .map_err(|_| invalid("no deployment holds the input file for batches"))?
            .clone();
        let stored = if self.endpoint.takes_stored_lines(&deployment) {
            if bounds
                .iter()
                .any(|bound| bound.model_group != deployment.model_group_id)
            {
                return Err(invalid(
                    "the input file has lines for a model group this deployment does not serve",
                ));
            }
            Some(self.resources.batch_input(&row).await?)
        } else {
            None
        };
        let version = price_version(&snapshot)?;
        let priced_at = self.clock.now();
        let plan = self.plan(
            &snapshot,
            principal,
            &deployment,
            (bounds.as_slice(), &row),
            (version, priced_at),
        )?;
        let tokens = plan.input.saturating_add(plan.output);
        let mut effects = vec![AdmitEffect::VerifyBatchBounds {
            file: file.id.clone(),
            expected: bounds_digest(&bounds),
        }];
        effects.extend(reserve_enqueued(&principal.facts, tokens));
        let metadata = json!({
            "input_file_id": req.input_file_id,
            "endpoint": req.endpoint,
            "completion_window": req.completion_window,
            "metadata": req.metadata,
            "price_tier_fallback": plan.fallback.len(),
        });
        let created = BatchCreate {
            input_file: provider_file,
            endpoint: endpoint.url(),
            metadata: req.metadata,
            stored,
        };
        let admission = JobAdmission {
            bound: plan.bound,
            priced_at,
            unboundable: plan.unboundable,
            input: InputTokens {
                uncached: plan.input,
                cache_read: 0,
            },
            max_output: plan.output,
            tags: Vec::new(),
            requested_class: None,
            end_user: RequestIdentities {
                header: None,
                body_user: None,
                anthropic_user_id: None,
                safety_identifier: None,
            },
            completion_window: Duration::from_secs(24 * 3600),
            metadata,
            effects,
            child_of: None,
        };
        let job = self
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
        self.view(principal, &job, None).await
    }

    /// A batch no deployment runs: the gateway calls the model for each line, on behalf of the
    /// caller, and stores the results on the deployment that holds the input file.
    async fn create_executed(
        &self,
        principal: &Principal,
        request_id: RequestId,
        req: &batches::CreateRequest,
        endpoint: BatchEndpoint,
        file: &ResourceRow,
        refs: &ResourceRefSet,
    ) -> Result<batches::Batch, AppError> {
        let refused = || invalid("no deployment holds the input file for batches");
        let runner = self.executed.as_ref().ok_or_else(refused)?;
        let snapshot = self.snapshot.load();
        let deployment = file
            .placement
            .iter()
            .flat_map(|group| group_deployments(&snapshot, principal, *group))
            .find(|d| refs.allows(d.id) && runner.serves(d))
            .ok_or_else(refused)?;
        let caller = Arc::new(principal.clone());
        let job = runner
            .create(ExecutedCreate {
                principal: &caller,
                request_id,
                group: deployment.model_group_id,
                deployment: &deployment,
                endpoint,
                input_file: &req.input_file_id,
                metadata: req.metadata.clone(),
            })
            .await?;
        self.view(principal, &job, None).await
    }

    /// The money bound and the token counts of the batch. Bounds that are stored are priced per
    /// model group on the batch channel of the creation's price version. A file without stored
    /// bounds is bounded by its size and the model's context, and a hard budget refuses it.
    fn plan(
        &self,
        snapshot: &crate::config::Snapshot,
        principal: &Principal,
        deployment: &DeploymentRow,
        (bounds, file): (&[GroupBound], &ResourceRow),
        (version, priced_at): (PriceVersion, jiff::Timestamp),
    ) -> Result<Plan, AppError> {
        let stored = !bounds.is_empty();
        let conservative;
        let rows: &[GroupBound] = if stored {
            bounds
        } else {
            conservative = [self.conservative(snapshot, deployment, file)];
            &conservative
        };
        let mut amount = Money::new(Default::default());
        let mut units = std::collections::BTreeMap::new();
        let mut fallback = BTreeSet::new();
        let (mut input, mut output) = (0u64, 0u64);
        let mut unboundable = (!stored).then_some(Unboundable {
            unit: "batch_input_bounds",
            reason: "missing",
        });
        for row in rows {
            input = input.saturating_add(row.input_tokens);
            output = output.saturating_add(row.output_tokens);
            if row.image_units > 0 {
                unboundable = unboundable.or(Some(Unboundable {
                    unit: "image_units",
                    reason: "unpriced",
                }));
            }
            let priced =
                self.price_group(snapshot, principal, deployment, row, (version, priced_at));
            match priced {
                Ok((bound, tiers)) => {
                    amount = amount
                        .checked_add(bound.amount)
                        .map_err(|_| invalid("the batch bound overflows"))?;
                    for (meter, quantity) in bound.units {
                        let sum = units
                            .get(&meter)
                            .map_or(quantity.value(), |held: &Quantity| {
                                held.value() + quantity.value()
                            });
                        if let Ok(total) = Quantity::new(sum) {
                            units.insert(meter, total);
                        }
                    }
                    fallback.extend(tiers);
                }
                Err(reason) => unboundable = unboundable.or(Some(reason)),
            }
        }
        Ok(Plan {
            bound: UpperBound {
                amount,
                units,
                price_version: version,
            },
            unboundable,
            input,
            output,
            fallback,
        })
    }

    fn conservative(
        &self,
        snapshot: &crate::config::Snapshot,
        deployment: &DeploymentRow,
        file: &ResourceRow,
    ) -> GroupBound {
        let lines = file
            .bytes
            .unwrap_or(0)
            .div_ceil(self.cfg.min_line_bytes.max(1))
            .clamp(1, MAX_BATCH_LINES);
        let caps = snapshot
            .catalog_for(deployment.owner_org)
            .and_then(|catalog| lookup(catalog, &deployment.provider, &deployment.upstream_model))
            .map(|entry| &entry.capabilities);
        GroupBound {
            endpoint: BatchEndpoint::ChatCompletions,
            model_group: deployment.model_group_id,
            line_count: lines,
            input_tokens: lines.saturating_mul(
                caps.and_then(|c| c.max_input_tokens)
                    .unwrap_or(u64::MAX / MAX_BATCH_LINES),
            ),
            output_tokens: lines.saturating_mul(
                caps.and_then(|c| c.max_output_tokens)
                    .unwrap_or(u64::MAX / MAX_BATCH_LINES),
            ),
            image_units: 0,
            computed_with: "file_size".to_owned(),
        }
    }

    fn price_group(
        &self,
        snapshot: &crate::config::Snapshot,
        principal: &Principal,
        exec: &DeploymentRow,
        row: &GroupBound,
        (version, priced_at): (PriceVersion, jiff::Timestamp),
    ) -> Result<(UpperBound, BTreeSet<Meter>), Unboundable> {
        let missing = Unboundable {
            unit: "cost",
            reason: "price_missing",
        };
        let priced_by = group_deployments(snapshot, principal, row.model_group)
            .into_iter()
            .find(|d| d.provider == exec.provider)
            .ok_or(missing)?;
        let entry = snapshot
            .priced_entry(&priced_by, &priced_by.upstream_model, priced_at)
            .ok_or(missing)?;
        let inputs = BoundInputs {
            input_tokens: Some(row.input_tokens),
            output_cap: Some(row.output_tokens),
            n: 1,
            ..BoundInputs::default()
        };
        let ctx = PricingContext {
            at: priced_at,
            explicit_cache: false,
            price_version: version,
        };
        let prices = &entry.lowered.prices;
        let adjustments = &entry.lowered.adjustments;
        let call = Usage {
            service_tier: ServiceTier::Batch,
            ..Usage::estimated()
        };
        let usage = token_bound_usage(prices, adjustments, &inputs, &call, &ctx)?;
        priced_upper_bound(prices, adjustments, &usage, &ctx)
    }

    /// Whether the batch `raw` runs on a deployment of `provider` that the caller's organization
    /// sees (always, with no provider named). A batch the gateway runs itself, an id the caller
    /// cannot see and an unknown id run on no provider's deployment: the prefixed routes answer
    /// each with the one `NotFound` of the unprefixed routes.
    async fn on_provider(
        &self,
        principal: &Principal,
        raw: &str,
        provider: Option<&str>,
    ) -> Result<bool, AppError> {
        let Some(named) = provider else {
            return Ok(true);
        };
        let row = match self.jobs.visible(raw, JobKind::Batch, principal).await {
            Ok(row) => row,
            Err(AppError::NotFound) => return Ok(false),
            Err(error) => return Err(error),
        };
        Ok(self
            .snapshot
            .load()
            .deployment(principal.org, row.deployment)
            .is_some_and(|(deployment, _)| deployment.provider == named))
    }

    /// `NotFound` unless the batch `raw` runs on a deployment of `provider`.
    async fn require_provider(
        &self,
        principal: &Principal,
        raw: &str,
        provider: Option<&str>,
    ) -> Result<(), AppError> {
        if self.on_provider(principal, raw, provider).await? {
            Ok(())
        } else {
            Err(AppError::NotFound)
        }
    }

    /// One batch (`GET /v1/batches/{id}`; `GET /{provider}/v1/batches/{id}` answers only a batch
    /// on a deployment of that provider).
    pub async fn get(
        &self,
        principal: &Principal,
        raw: &str,
        provider: Option<&str>,
    ) -> Result<batches::Batch, AppError> {
        self.require_provider(principal, raw, provider).await?;
        let found = match self.jobs.get(&*self.endpoint, raw, principal).await {
            Err(AppError::NotFound) => match &self.executed {
                Some(runner) => self.jobs.get(&*runner.endpoint(), raw, principal).await?,
                None => return Err(AppError::NotFound),
            },
            other => other?,
        };
        self.view(principal, &found.row, found.live.as_ref()).await
    }

    /// The caller's batches (`GET /v1/batches`); with a provider named (`GET
    /// /{provider}/v1/batches`) only those on a deployment of that provider, the page filled from
    /// as many listing pages as it takes.
    pub async fn list(
        &self,
        principal: &Principal,
        after: Option<&str>,
        limit: Option<u32>,
        provider: Option<&str>,
    ) -> Result<batches::BatchPage, AppError> {
        let limit = limit.unwrap_or(20).clamp(1, LIST_MAX);
        let wanted = usize::try_from(limit).unwrap_or(usize::MAX);
        let mut picked = Vec::new();
        let mut cursor = after.map(str::to_owned);
        loop {
            let rows = self
                .resources
                .list(
                    principal,
                    JobKind::Batch.name(),
                    cursor.as_deref(),
                    limit.saturating_add(1),
                )
                .await?;
            for row in &rows {
                if picked.len() > wanted {
                    break;
                }
                if self
                    .on_provider(principal, row.id.as_str(), provider)
                    .await?
                {
                    picked.push(row.id.to_string());
                }
            }
            if picked.len() > wanted || rows.len() <= wanted {
                break;
            }
            cursor = rows.last().map(|row| row.id.to_string());
        }
        let has_more = picked.len() > wanted;
        let mut data = Vec::new();
        for id in picked.iter().take(wanted) {
            data.push(self.get(principal, id, None).await?);
        }
        Ok(batches::BatchPage {
            object: Some("list".to_owned()),
            first_id: data
                .first()
                .map_or(Nullable::Null, |b| Nullable::Value(b.id.clone())),
            last_id: data
                .last()
                .map_or(Nullable::Null, |b| Nullable::Value(b.id.clone())),
            data,
            has_more: Some(has_more),
            extra: Extra::new(),
        })
    }

    /// Records the cancel and answers `cancelling` at once (`POST /v1/batches/{id}/cancel`;
    /// `POST /{provider}/v1/batches/{id}/cancel` cancels only a batch on a deployment of that
    /// provider and records nothing for any other).
    pub async fn cancel(
        &self,
        principal: &Principal,
        raw: &str,
        provider: Option<&str>,
    ) -> Result<batches::Batch, AppError> {
        self.require_provider(principal, raw, provider).await?;
        let row = match self.jobs.cancel(JobKind::Batch, raw, principal).await {
            Err(AppError::NotFound) if self.executed.is_some() => {
                self.jobs
                    .cancel(JobKind::GatewayBatch, raw, principal)
                    .await?
            }
            other => other?,
        };
        self.view(principal, &row, None).await
    }

    /// The batch as the client sees it, built from the gateway's rows: the ids are the gateway's
    /// and the provider's own never leaves.
    async fn view(
        &self,
        principal: &Principal,
        row: &AsyncJobRow,
        live: Option<&batches::Batch>,
    ) -> Result<batches::Batch, AppError> {
        let resource = self.resources.get(row.job.as_str(), principal).await?;
        let children = self
            .resources
            .list_children(principal, &row.job, None, LIST_MAX)
            .await?;
        let file_of = |role: &str| -> Nullable<String> {
            children
                .iter()
                .find(|child| child.metadata.get("role").and_then(Value::as_str) == Some(role))
                .map_or(Nullable::Null, |child| {
                    Nullable::Value(child.id.to_string())
                })
        };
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
                .unwrap_or_else(|| "in_progress".to_owned()),
        };
        let mut extra = Extra::new();
        extra.insert("created_at".to_owned(), json!(row.created_at.as_second()));
        if let Some(metadata) = resource.metadata.get("metadata").filter(|m| !m.is_null()) {
            extra.insert("metadata".to_owned(), metadata.clone());
        }
        if let Some(error) = &row.last_error {
            extra.insert("last_error".to_owned(), json!(error));
        }
        Ok(batches::Batch {
            id: row.job.to_string(),
            status,
            object: Some("batch".to_owned()),
            endpoint: text("endpoint"),
            input_file_id: text("input_file_id"),
            completion_window: text("completion_window"),
            output_file_id: file_of(OUTPUT_ROLE),
            error_file_id: file_of(ERROR_ROLE),
            request_counts: live
                .and_then(|b| b.request_counts.clone())
                .or_else(|| recorded_counts(&resource.metadata)),
            extra,
        })
    }
}
