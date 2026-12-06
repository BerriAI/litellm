//! Asynchronous provider jobs (design §8.18.6): the endpoint contract, the service that creates,
//! reads, cancels and deletes jobs, and the access to a job's provider side that the service and
//! the poller share.
//!
//! A job is a managed resource whose id the client holds. Who may see it is judged on the row
//! read from the database, never on the request, and every refusal is one `NotFound`. A provider
//! error that reaches a client-visible field goes through `AppError::client_message` first.

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::admission::models::Resolution;
use litellm_domain::billing::{
    CallEnd, OperationRole, SettlementBasis, SettlementContract, Slot, UsageOrigin,
};
use litellm_domain::cost::apply::{CostBreakdown, PricingContext};
use litellm_domain::cost::bound::{
    BilledUnits, PRICE_MISSING, Unboundable, UpperBound, price_upper_bound, require_prices,
};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{DeploymentId, ModelGroupId, OperationId, OrgId, RequestId};
use litellm_domain::jobs::{JobKind, JobTerminal, deadline};
use litellm_domain::managed::ManagedId;
use litellm_domain::managed::ownership::{client_visible, visible};
use litellm_domain::money::{Money, Quantity};
use litellm_domain::ratelimit::InputTokens;
use litellm_domain::resource::{ResourceRef, TargetRef};
use litellm_domain::responses::Access;
use litellm_domain::state::async_job::AsyncJobState;
use litellm_domain::usage::detail::{EndpointFamily, UsageDetail};
use litellm_domain::usage::{ServiceUnit, Usage};
use litellm_ports::async_jobs::{
    AsyncJobRepo, AsyncJobRow, CancelRequest, JobStoreError, NewAsyncJob, Park, StreamedRun,
};
use litellm_ports::billing::{
    AdmitEffect, BillingError, BillingRepo, OperationKey, SettleEffect, SettleOutcome, Settled,
    SettlementBatch, Suspension,
};
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    CancelAck, JobPoll, ProviderJobRef, ProviderResourceRef, ResolvedCredentials, UpstreamError,
    within_request,
};
use litellm_ports::responses::SealedBytes;
use serde_json::Value;

use crate::admission::{AdmissionFailure, AdmissionShape, CallPlan, PlannedOp};
use crate::auth::{Principal, resolve_requested_model};
use crate::billing::{Pricing, settle_item_for_end};
use crate::config::{Snapshot, SnapshotHandle};
use crate::error::AppError;
use crate::inference::{
    CallAdmission, CredentialResolver, OwnedPricing, charge_of, failed, settle_with_retries,
};
use crate::resources::{BindingSealer, ManagedResourceService, owner_of};
use crate::responses::expand::viewer_of;
use crate::router::{deployment_row, group_deployments};

/// Settings of the job framework.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JobsConfig {
    /// How long a claimed job is held by its poller before another instance may claim it.
    pub poll_lease: Duration,
    /// Jobs one claim takes.
    pub claim_batch: u32,
    /// The pause between two claims when nothing was due.
    pub poll_interval: Duration,
    /// The wait before the first poll of a new job.
    pub first_poll_in: Duration,
    /// Jobs one instance polls at once.
    pub concurrency: usize,
    /// How many times a ledger write that PostgreSQL did not confirm is retried at creation.
    pub settle_retries: u32,
    /// How long an assistants run that stopped for tool outputs waits for them, unless the
    /// provider expires the run first.
    pub assistants_run_input_ttl: Duration,
}

impl JobsConfig {
    /// When a run that stopped at `now` for the client's input is abandoned: after
    /// `assistants_run_input_ttl`, or when the provider expires it, whichever is first.
    pub fn abandon_at(&self, now: Timestamp, expires_at: Option<Timestamp>) -> Timestamp {
        let ttl = jiff::SignedDuration::try_from(self.assistants_run_input_ttl)
            .unwrap_or(jiff::SignedDuration::MAX);
        let by_ttl = now.checked_add(ttl).unwrap_or(Timestamp::MAX);
        expires_at.map_or(by_ttl, |expiry| expiry.min(by_ttl))
    }
}

impl Default for JobsConfig {
    fn default() -> JobsConfig {
        JobsConfig {
            poll_lease: Duration::from_secs(120),
            claim_batch: 16,
            poll_interval: Duration::from_secs(5),
            first_poll_in: Duration::from_secs(30),
            concurrency: 8,
            settle_retries: 3,
            assistants_run_input_ttl: Duration::from_secs(3600),
        }
    }
}

/// The deployment a provider call of a job is made on, with the credentials it needs.
#[derive(Clone, Copy)]
pub struct JobTarget<'a> {
    pub deployment: &'a DeploymentRow,
    pub credentials: &'a ResolvedCredentials,
    /// The organization the job belongs to.
    pub org: OrgId,
    /// What the creation recorded of the job; empty while the job is being created.
    pub metadata: &'a Value,
}

impl fmt::Debug for JobTarget<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JobTarget")
            .field("deployment", &self.deployment.id)
            .finish_non_exhaustive()
    }
}

/// A resource a finished job produced, as the endpoint reports it.
#[derive(Debug, Clone)]
pub struct DerivedSpec {
    pub kind: &'static str,
    pub prefix: &'static str,
    pub provider_ref: ProviderResourceRef,
    pub metadata: Value,
    pub bytes: Option<u64>,
}

/// What a job that reached a terminal state used, as the provider reports it.
#[derive(Debug, Clone)]
pub struct Finalized {
    pub usage: Usage,
    pub basis: SettlementBasis,
    pub evidence: Option<Value>,
    pub derived: Vec<DerivedSpec>,
    /// An amount that replaces the priced usage.
    pub charge: Option<JobCharge>,
}

/// What replaces the priced usage of a job that cannot be priced from its usage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobCharge {
    /// What a run that ended without reporting any usage was charged at the stop; its basis is
    /// partial evidence.
    Amount(Money),
    /// The bound the operation holds: a batch with an answered row whose usage could not be read
    /// settles at what it was admitted with, through the ledger's one settlement at the
    /// reservation (`SettleItem::settle_at_reservation`, user ruling 2026-12-05).
    Reserved,
}

/// What a job that stopped for input reports: when the provider expires it, and the usage it
/// already showed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Awaiting {
    pub expires_at: Option<Timestamp>,
    pub observed_usage: Option<Value>,
}

/// The provider calls of one kind of job. An implementation holds the adapters it needs.
pub trait JobEndpoint: Send + Sync + 'static {
    type Create: Send + Sync;
    type Status: Send + Sync + 'static;

    const KIND: JobKind;
    /// The lower-case prefix of the gateway ids of the kind (`batch` in `batch-lgw_<ULID>`).
    const PREFIX: &'static str;

    /// Starts the job. An error that proves nothing was sent settles as not invoked, a refusal
    /// the adapter declares as not billed as proven zero, and anything else leaves the operation
    /// uncertain: a submission is never retried, because the upstream may have started a job
    /// that is paid for.
    fn submit<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        req: &'a Self::Create,
    ) -> BoxFuture<'a, Result<ProviderJobRef, UpstreamError>>;

    fn poll<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        job: &'a ProviderJobRef,
    ) -> BoxFuture<'a, Result<JobPoll<Self::Status>, UpstreamError>>;

    fn cancel<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        job: &'a ProviderJobRef,
    ) -> BoxFuture<'a, Result<CancelAck, UpstreamError>>;

    /// The authoritative usage and the resources of a job that reached `terminal`.
    fn finalize<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        job: &'a ProviderJobRef,
        status: &'a Self::Status,
        terminal: JobTerminal,
    ) -> BoxFuture<'a, Result<Finalized, UpstreamError>>;

    /// The provider's name for the state of `status`.
    fn label(status: &Self::Status) -> String;

    /// Whether `status` is a stop for input only the client can give, which no poll moves on.
    fn awaiting_input(_status: &Self::Status) -> Option<Awaiting> {
        None
    }

    /// What contradicts the usage of the end `status` against what the job showed before, if
    /// anything: the end still settles on the usage it reports.
    fn anomaly(_status: &Self::Status, _metadata: &Value) -> Option<Value> {
        None
    }

    /// The HTTP statuses of a refused submission that the provider's contract says are not billed.
    fn no_charge(&self, _deployment: &DeploymentRow) -> BTreeSet<u16> {
        BTreeSet::new()
    }
}

/// A provider status the poller holds between its poll and its finalization, kind erased.
pub struct Observed(Box<dyn Any + Send + Sync>);

impl fmt::Debug for Observed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Observed(..)")
    }
}

/// How a poll turned out, kind erased.
#[derive(Debug)]
pub enum DriverPoll {
    Running {
        label: String,
    },
    AwaitingInput {
        label: String,
        awaiting: Awaiting,
    },
    Terminal {
        label: String,
        terminal: JobTerminal,
        status: Observed,
    },
    NotFound,
}

/// The poller's view of a [`JobEndpoint`].
pub trait JobDriver: Send + Sync {
    fn kind(&self) -> JobKind;

    fn poll<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        job: &'a ProviderJobRef,
    ) -> BoxFuture<'a, Result<DriverPoll, UpstreamError>>;

    fn cancel<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        job: &'a ProviderJobRef,
    ) -> BoxFuture<'a, Result<CancelAck, UpstreamError>>;

    fn finalize<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        job: &'a ProviderJobRef,
        status: &'a Observed,
        terminal: JobTerminal,
    ) -> BoxFuture<'a, Result<Finalized, UpstreamError>>;

    fn anomaly(&self, status: &Observed, metadata: &Value) -> Option<Value>;
}

fn mismatch() -> UpstreamError {
    UpstreamError {
        class: litellm_domain::router::UpstreamErrorClass::Server,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: false,
    }
}

impl<E: JobEndpoint> JobDriver for E {
    fn kind(&self) -> JobKind {
        E::KIND
    }

    fn poll<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        job: &'a ProviderJobRef,
    ) -> BoxFuture<'a, Result<DriverPoll, UpstreamError>> {
        Box::pin(async move {
            Ok(match JobEndpoint::poll(self, target, job).await? {
                JobPoll::Running(status) => match E::awaiting_input(&status) {
                    Some(awaiting) => DriverPoll::AwaitingInput {
                        label: E::label(&status),
                        awaiting,
                    },
                    None => DriverPoll::Running {
                        label: E::label(&status),
                    },
                },
                JobPoll::Terminal(status, terminal) => DriverPoll::Terminal {
                    label: E::label(&status),
                    terminal,
                    status: Observed(Box::new(status)),
                },
                JobPoll::NotFound => DriverPoll::NotFound,
            })
        })
    }

    fn cancel<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        job: &'a ProviderJobRef,
    ) -> BoxFuture<'a, Result<CancelAck, UpstreamError>> {
        JobEndpoint::cancel(self, target, job)
    }

    fn finalize<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        job: &'a ProviderJobRef,
        status: &'a Observed,
        terminal: JobTerminal,
    ) -> BoxFuture<'a, Result<Finalized, UpstreamError>> {
        Box::pin(async move {
            let status = status.0.downcast_ref::<E::Status>().ok_or_else(mismatch)?;
            JobEndpoint::finalize(self, target, job, status, terminal).await
        })
    }

    fn anomaly(&self, status: &Observed, metadata: &Value) -> Option<Value> {
        status
            .0
            .downcast_ref::<E::Status>()
            .and_then(|status| E::anomaly(status, metadata))
    }
}

/// The drivers of the kinds this instance serves.
#[derive(Clone, Default)]
pub struct JobDrivers(Vec<Arc<dyn JobDriver>>);

impl JobDrivers {
    pub fn with<E: JobEndpoint>(mut self, endpoint: Arc<E>) -> JobDrivers {
        self.0.push(endpoint);
        self
    }

    pub(crate) fn of(&self, kind: JobKind) -> Option<&Arc<dyn JobDriver>> {
        self.0.iter().find(|driver| driver.kind() == kind)
    }
}

/// The ledger writes of the poller, object safe.
pub trait JobLedger: Send + Sync {
    fn settle(&self, batch: SettlementBatch) -> BoxFuture<'_, Result<Settled, BillingError>>;

    fn suspend<'a>(
        &'a self,
        op: OperationId,
        job: ManagedId,
        poll_generation: u64,
        cause: Suspension,
    ) -> BoxFuture<'a, Result<(), BillingError>>;

    fn submit_evidence<'a>(
        &'a self,
        op: OperationId,
        basis: SettlementBasis,
        detail: UsageDetail,
        cost: CostBreakdown,
        evidence: Value,
    ) -> BoxFuture<'a, Result<SettleOutcome, BillingError>>;
}

impl<B: BillingRepo> JobLedger for B {
    fn settle(&self, batch: SettlementBatch) -> BoxFuture<'_, Result<Settled, BillingError>> {
        Box::pin(BillingRepo::settle(self, batch))
    }

    fn suspend<'a>(
        &'a self,
        op: OperationId,
        job: ManagedId,
        poll_generation: u64,
        cause: Suspension,
    ) -> BoxFuture<'a, Result<(), BillingError>> {
        Box::pin(BillingRepo::suspend_async_job(
            self,
            op,
            job,
            poll_generation,
            cause,
        ))
    }

    fn submit_evidence<'a>(
        &'a self,
        op: OperationId,
        basis: SettlementBasis,
        detail: UsageDetail,
        cost: CostBreakdown,
        evidence: Value,
    ) -> BoxFuture<'a, Result<SettleOutcome, BillingError>> {
        Box::pin(BillingRepo::submit_evidence(
            self, op, basis, detail, cost, evidence,
        ))
    }
}

/// What a store failure becomes.
pub(crate) fn job_store_error(error: JobStoreError) -> AppError {
    match error {
        JobStoreError::Db(detail) => {
            tracing::error!(event = "job_store_unavailable", %detail);
            AppError::Admission(crate::admission::AdmissionFailure::PersistenceUnavailable)
        }
        JobStoreError::Corrupt(detail) => {
            tracing::error!(event = "job_data_unreadable", %detail);
            AppError::Internal("stored job data is unreadable")
        }
        JobStoreError::InvalidTransition { from, event } => {
            tracing::error!(event = "job_transition_refused", from, transition = event);
            AppError::Internal("a job event does not apply to its state")
        }
    }
}

/// The data a provider job reference is sealed to: the job.
pub fn job_aad(job: &ManagedId) -> Vec<u8> {
    format!("job:{job}").into_bytes()
}

/// The endpoint family a kind of job is metered under.
pub(crate) fn family_of(kind: JobKind) -> EndpointFamily {
    match kind {
        JobKind::Batch | JobKind::GatewayBatch => EndpointFamily::Batches,
        JobKind::FineTune => EndpointFamily::FineTuning,
        JobKind::Video => EndpointFamily::Video,
        JobKind::EvalRun => EndpointFamily::EvalRuns,
        JobKind::AssistantsRun => EndpointFamily::AssistantRuns,
        JobKind::Interaction => EndpointFamily::Interactions,
    }
}

/// The usage event detail of a job served by `deployment`.
pub(crate) fn service_detail(
    kind: JobKind,
    deployment: &DeploymentRow,
    usage: Usage,
) -> UsageDetail {
    UsageDetail::Service {
        family: family_of(kind),
        target: TargetRef::ModelGroup(deployment.model_group_id),
        deployment: Some(deployment.id),
        provider: deployment.provider.clone(),
        usage,
    }
}

/// A job request body as `T`. The body is one JSON document in which no object repeats a key:
/// a parser that keeps the first of two equal keys and one that keeps the last read different
/// requests, so the one the gateway checked could differ from the one the provider is sent.
pub fn decode_body<T: serde::de::DeserializeOwned>(body: &[u8]) -> Result<T, AppError> {
    crate::inference::unique_keys(body).map_err(|reason| AppError::InvalidRequest { reason })?;
    serde_json::from_slice(body).map_err(|_| AppError::InvalidRequest {
        reason: "the request body is not a valid request for this endpoint".to_owned(),
    })
}

/// The model group a request that names `model` is placed on, and the model a wildcard group
/// captured.
pub(crate) fn resolve_group(
    snapshot: &Snapshot,
    principal: &Principal,
    model: &str,
) -> Result<(ModelGroupId, Option<String>), AppError> {
    match resolve_requested_model(snapshot, principal, model) {
        Resolution::Resolved(resolved) => Ok((resolved.group, resolved.captured)),
        Resolution::Unavailable(group) => Err(AppError::ModelUnavailable { group }),
        Resolution::NotFound => Err(AppError::ModelNotFound),
    }
}

/// Whether `principal` may use `deployment` of `group` now: the group is one it is authorized for
/// and the deployment is still enabled in it. A job created on a deployment, or built on a job that
/// ran there, is judged by this at creation, whatever was true when the earlier job was made.
pub(crate) fn authorize_deployment(
    snapshot: &Snapshot,
    principal: &Principal,
    group: ModelGroupId,
    deployment: DeploymentId,
) -> Result<(), AppError> {
    if group_deployments(snapshot, principal, group)
        .iter()
        .any(|row| row.id == deployment)
    {
        return Ok(());
    }
    Err(AppError::ModelNotFound)
}

/// The price version a job created now is admitted under.
pub(crate) fn current_price_version(snapshot: &Snapshot) -> Result<PriceVersion, AppError> {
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

/// The money bound of `quantity` of the `unit` a job on the model `deployment` serves bills, at the
/// catalog price of the version the job is admitted under. A unit the catalog does not price is
/// refused with `price_missing` under every scope, and is checked before the quantity
/// ([协调方按推荐裁定 2026-12-06：ruling 118]), so an unknown quantity never masks it.
pub(crate) fn service_bound(
    snapshot: &Snapshot,
    deployment: &DeploymentRow,
    model: &str,
    unit: ServiceUnit,
    quantity: Result<Quantity, Unboundable>,
    version: PriceVersion,
    now: Timestamp,
) -> Result<UpperBound, Unboundable> {
    let entry = snapshot
        .priced_entry(deployment, model, now)
        .ok_or(Unboundable {
            unit: "cost",
            reason: PRICE_MISSING,
        })?;
    let ctx = PricingContext {
        at: now,
        explicit_cache: false,
        price_version: version,
    };
    let prices = &entry.lowered.prices;
    let adjustments = &entry.lowered.adjustments;
    let billed = BilledUnits::of(&Usage::estimated()).service(unit.clone());
    require_prices(prices, adjustments, &billed, &ctx)?;
    let usage = Usage {
        service: BTreeMap::from([(unit, quantity?)]),
        ..Usage::estimated()
    };
    price_upper_bound(prices, adjustments, &usage, &ctx)
}

impl JobAdmission {
    /// The admission of a job that is metered in service units and takes no inference tokens: the
    /// bound when the units are priced, else a zero bound the hard budgets refuse.
    pub(crate) fn for_service(
        bound: Result<UpperBound, Unboundable>,
        (version, priced_at): (PriceVersion, Timestamp),
        metadata: Value,
    ) -> JobAdmission {
        let (bound, unboundable) = match bound {
            Ok(bound) => (bound, None),
            Err(reason) => (
                UpperBound {
                    amount: Money::ZERO,
                    units: BTreeMap::new(),
                    price_version: version,
                },
                Some(reason),
            ),
        };
        JobAdmission {
            bound,
            unboundable,
            priced_at,
            input: InputTokens {
                uncached: 0,
                cache_read: 0,
            },
            max_output: 0,
            tags: Vec::new(),
            requested_class: None,
            end_user: RequestIdentities {
                header: None,
                body_user: None,
                anthropic_user_id: None,
                safety_identifier: None,
            },
            completion_window: Duration::ZERO,
            metadata,
            effects: Vec::new(),
            child_of: None,
        }
    }
}

const STATUS_MAX: usize = 64;

/// A provider's status word as the gateway keeps it: short, and only letters, digits and `_-.`.
pub(crate) fn sanitize_status(label: &str) -> String {
    label
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
        .take(STATUS_MAX)
        .collect()
}

/// The provider side of a stored job, opened for one call: its deployment, the credentials of its
/// organization and the plain provider reference.
pub(crate) struct OpenJob {
    pub(crate) deployment: DeploymentRow,
    pub(crate) credentials: ResolvedCredentials,
    pub(crate) reference: ProviderJobRef,
    pub(crate) org: OrgId,
    pub(crate) metadata: Value,
}

impl OpenJob {
    pub(crate) fn target(&self) -> JobTarget<'_> {
        JobTarget {
            deployment: &self.deployment,
            credentials: &self.credentials,
            org: self.org,
            metadata: &self.metadata,
        }
    }
}

/// Opens a job's provider side from its database row: the deployment is the row's own, never one
/// the request names.
#[derive(Clone)]
pub(crate) struct JobAccess {
    snapshot: SnapshotHandle,
    credentials: Arc<dyn CredentialResolver>,
    sealer: Arc<dyn BindingSealer>,
}

impl JobAccess {
    pub(crate) fn new(
        snapshot: SnapshotHandle,
        credentials: Arc<dyn CredentialResolver>,
        sealer: Arc<dyn BindingSealer>,
    ) -> JobAccess {
        JobAccess {
            snapshot,
            credentials,
            sealer,
        }
    }

    pub(crate) async fn open(&self, row: &AsyncJobRow) -> Result<OpenJob, AppError> {
        let deployment = {
            let snapshot = self.snapshot.load();
            deployment_row(&snapshot, row.owner.org, row.deployment)
                .cloned()
                .ok_or(AppError::Internal("a job's deployment is not configured"))?
        };
        let sealed = row
            .provider_job_ref
            .as_ref()
            .ok_or(AppError::Internal("a job has no provider reference"))?;
        let plain = self
            .sealer
            .open(row.owner.team, &job_aad(&row.job), sealed.as_slice())
            .await
            .map_err(crate::resources::seal_error)?;
        let text = String::from_utf8(plain.to_vec())
            .map_err(|_| AppError::Internal("a job reference is not text"))?;
        let credentials = self.credentials.resolve(&deployment, None).await?;
        Ok(OpenJob {
            deployment,
            credentials,
            reference: ProviderJobRef::new(text),
            org: row.owner.org,
            metadata: row.metadata.clone(),
        })
    }

    pub(crate) async fn seal(
        &self,
        team: litellm_domain::ids::TeamId,
        job: &ManagedId,
        reference: &ProviderJobRef,
    ) -> Result<SealedBytes, AppError> {
        self.sealer
            .seal(team, &job_aad(job), reference.expose().as_bytes())
            .await
            .map(SealedBytes::new)
            .map_err(crate::resources::seal_error)
    }

    pub(crate) async fn seal_derived(
        &self,
        team: litellm_domain::ids::TeamId,
        resource: &ManagedId,
        deployment: litellm_domain::ids::DeploymentId,
        reference: &ProviderResourceRef,
    ) -> Result<SealedBytes, AppError> {
        self.sealer
            .seal(
                team,
                &crate::resources::binding_aad(resource, deployment),
                reference.expose().as_bytes(),
            )
            .await
            .map(SealedBytes::new)
            .map_err(crate::resources::seal_error)
    }
}

/// What the endpoint knows about a job it creates, before any money is reserved.
#[derive(Debug, Clone)]
pub struct JobAdmission {
    pub bound: UpperBound,
    /// The instant the bound was priced at, recorded on the job's operation: the settlement of the
    /// job, whenever its poller reaches it, resolves the cost adjustment at it (§8.8).
    pub priced_at: Timestamp,
    pub unboundable: Option<Unboundable>,
    pub input: InputTokens,
    pub max_output: u64,
    pub tags: Vec<String>,
    pub requested_class: Option<String>,
    pub end_user: RequestIdentities,
    /// The batch's own completion window; other kinds ignore it.
    pub completion_window: Duration,
    pub metadata: Value,
    /// Writes the admission transaction makes with the job's operation (a batch's checks of its
    /// input and its queued-token reservation).
    pub effects: Vec<AdmitEffect>,
    /// The resource the job is a child of, when it is one.
    pub child_of: Option<ChildOf>,
}

/// The parent of a job that is a child resource, with the parent's own id on the deployment.
#[derive(Debug, Clone)]
pub struct ChildOf {
    pub parent: ManagedId,
    pub parent_provider: ProviderResourceRef,
}

/// A job that waits for input as the poller parked it, read back from its row.
fn parked(row: &AsyncJobRow) -> Option<Park> {
    let stop_bound = row
        .metadata
        .get("stop_bound")
        .and_then(Value::as_str)
        .and_then(|text| text.parse::<rust_decimal::Decimal>().ok())?;
    Some(Park {
        provider_status: row.provider_status.clone().unwrap_or_default(),
        abandon_at: row.deadline_at,
        stop_bound: Money::new(stop_bound),
        observed_usage: row
            .metadata
            .get("observed_usage")
            .filter(|usage| !usage.is_null())
            .cloned(),
    })
}

/// A job that waits for input and the input that lets it go on.
pub(crate) struct Continuation<'a, E: JobEndpoint> {
    pub(crate) principal: &'a Principal,
    pub(crate) row: &'a AsyncJobRow,
    pub(crate) open: &'a OpenJob,
    pub(crate) req: &'a E::Create,
    /// The bound of the phase the input starts, to be added to what the operation reserves.
    pub(crate) phase: Result<UpperBound, Unboundable>,
}

/// A request to create a job of kind `E`.
pub struct JobCreate<'a, E: JobEndpoint> {
    pub principal: &'a Principal,
    pub request_id: RequestId,
    pub group: ModelGroupId,
    /// A deployment of `group` the caller may use.
    pub deployment: &'a DeploymentRow,
    pub req: &'a E::Create,
    pub admission: JobAdmission,
}

/// A job the provider started on a request the gateway forwarded.
pub struct Adoption<'a> {
    pub principal: &'a Principal,
    pub ticket: crate::admission::Ticket,
    pub op: &'a OperationKey,
    pub deployment: litellm_domain::ids::DeploymentId,
    pub reference: &'a ProviderJobRef,
    pub metadata: Value,
    pub window: Duration,
    /// The model groups of the deployment the caller may use; empty is refused.
    pub placement: Vec<ModelGroupId>,
    /// The enqueued tokens the call reserved at admission.
    pub tokens: u64,
}

struct HandOff<'a> {
    ticket: crate::admission::Ticket,
    op: &'a OperationKey,
    owner: litellm_domain::responses::Owner,
    key: litellm_domain::ids::ApiKeyId,
    deployment: litellm_domain::ids::DeploymentId,
    placement: Vec<ModelGroupId>,
    reference: &'a ProviderJobRef,
    metadata: Value,
    window: Duration,
    tokens: u64,
    child_of: Option<ChildOf>,
}

/// What a streamed run is recorded with: whose it is, the id the client knows it by, where it ran and
/// the provider's reference to it.
pub struct StreamedRunSpec<'a> {
    pub job: ManagedId,
    pub internal_id: ulid::Ulid,
    pub owner: litellm_domain::responses::Owner,
    pub key: litellm_domain::ids::ApiKeyId,
    pub deployment: DeploymentId,
    pub group: ModelGroupId,
    pub reference: &'a ProviderJobRef,
    pub metadata: Value,
}

/// A job with what its provider currently says of it.
#[derive(Debug)]
pub struct JobView<S> {
    pub row: AsyncJobRow,
    pub live: Option<S>,
}

pub struct AsyncJobService {
    repo: Arc<dyn AsyncJobRepo>,
    resources: Arc<ManagedResourceService>,
    admission: Arc<dyn CallAdmission>,
    access: JobAccess,
    clock: Arc<dyn Clock>,
    ids: Arc<dyn IdGen>,
    snapshot: SnapshotHandle,
    cfg: JobsConfig,
}

/// What an [`AsyncJobService`] runs on.
pub struct JobServices {
    pub repo: Arc<dyn AsyncJobRepo>,
    pub resources: Arc<ManagedResourceService>,
    pub admission: Arc<dyn CallAdmission>,
    pub credentials: Arc<dyn CredentialResolver>,
    pub sealer: Arc<dyn BindingSealer>,
    pub snapshot: SnapshotHandle,
    pub clock: Arc<dyn Clock>,
    pub ids: Arc<dyn IdGen>,
}

impl AsyncJobService {
    pub fn new(parts: JobServices, cfg: JobsConfig) -> AsyncJobService {
        AsyncJobService {
            repo: parts.repo,
            resources: parts.resources,
            admission: parts.admission,
            access: JobAccess::new(parts.snapshot.clone(), parts.credentials, parts.sealer),
            clock: parts.clock,
            ids: parts.ids,
            snapshot: parts.snapshot,
            cfg,
        }
    }

    /// Creates a job (§8.18.6.2): admission, dispatch, the provider's submission, then the
    /// hand-off that makes the operation `async_pending` and inserts the job in one transaction.
    /// The caller is told of the job only after that commit. `deployment` must be one the caller
    /// may use in `group`.
    pub async fn create<E: JobEndpoint>(
        &self,
        endpoint: &E,
        c: JobCreate<'_, E>,
    ) -> Result<AsyncJobRow, AppError> {
        let JobCreate {
            principal,
            request_id,
            group,
            deployment,
            req,
            admission,
        } = c;
        let (owner, key) = owner_of(principal)?;
        authorize_deployment(&self.snapshot.load(), principal, group, deployment.id)?;
        let op_key = OperationKey {
            request_id,
            attempt_index: 0,
            part_index: 0,
            slot: Slot(0),
        };
        let price = admission.bound.price_version;
        let tokens = admission
            .input
            .uncached
            .saturating_add(admission.max_output);
        self.admission
            .gate(principal, AdmissionShape::CALL)
            .await
            .map_err(AppError::Admission)?;
        let plan = CallPlan {
            captured_model: None,
            served_group: group,
            deployment: Some(deployment.id),
            provider: Some(deployment.provider.clone()),
            tags: admission.tags,
            requested_class: admission.requested_class,
            end_user: admission.end_user,
            input: admission.input,
            max_output: admission.max_output,
            unboundable: admission.unboundable,
            n: 1,
            ops: vec![PlannedOp {
                key: op_key,
                role: OperationRole::Primary,
                parent: None,
                origin: UsageOrigin::User,
                resource: ResourceRef::ModelGroup(group),
                contract: SettlementContract::Metered,
                charge: charge_of(Some(deployment)),
                bound: admission.bound,
                priced_at: admission.priced_at,
            }],
            admit_effects: admission.effects,
        };
        let mut ticket = self
            .admission
            .admit(principal, AdmissionShape::CALL, plan)
            .await
            .map_err(AppError::Admission)?;
        let (op, event_at) = ticket
            .operations()
            .iter()
            .find(|admitted| admitted.key == op_key)
            .map(|admitted| (admitted.id, admitted.event_at))
            .ok_or(AppError::Internal("the job's operation was not admitted"))?;
        if let Err(error) = self.admission.dispatch(&mut ticket, &[op_key]).await {
            self.admission.abandon(ticket).await;
            return Err(AppError::Admission(error));
        }
        let pricing_entry = self.snapshot.load().priced_entry(
            deployment,
            &deployment.upstream_model,
            admission.priced_at,
        );
        let owned = OwnedPricing::new(pricing_entry.as_ref(), event_at, price);
        let credentials = match self.access.credentials.resolve(deployment, None).await {
            Ok(credentials) => credentials,
            Err(error) => {
                self.settle_refusal::<E>(
                    ticket,
                    op,
                    deployment,
                    CallEnd::NotInvoked,
                    &owned.view(),
                )
                .await?;
                return Err(error);
            }
        };
        let target = JobTarget {
            deployment,
            credentials: &credentials,
            org: owner.org,
            metadata: &admission.metadata,
        };
        let reference = match within_request(request_id, endpoint.submit(&target, req)).await {
            Ok(reference) => reference,
            Err(error) => {
                tracing::warn!(event = "job_submit_failed", kind = E::KIND.name(),
                    class = ?error.class, status = ?error.status);
                let end = failed(&error, &endpoint.no_charge(deployment));
                self.settle_refusal::<E>(ticket, op, deployment, end, &owned.view())
                    .await?;
                return Err(AppError::Upstream(error));
            }
        };
        let id = self
            .hand_off::<E>(HandOff {
                ticket,
                op: &op_key,
                owner,
                key,
                deployment: deployment.id,
                placement: vec![group],
                reference: &reference,
                metadata: admission.metadata,
                window: admission.completion_window,
                tokens,
                child_of: admission.child_of,
            })
            .await?;
        self.repo
            .get(&id)
            .await
            .map_err(job_store_error)?
            .ok_or(AppError::Internal("a job vanished after its hand-off"))
    }

    /// Registers a job the provider already started on the caller's own request (a batch created
    /// through a passthrough): the operation of the call becomes `async_pending` and the job is
    /// inserted for the owner of the caller's key, in one transaction. Nothing here reads an id
    /// from a request: `reference` is what the provider answered to this very call.
    pub async fn adopt<E: JobEndpoint>(&self, a: Adoption<'_>) -> Result<ManagedId, AppError> {
        let (owner, key) = owner_of(a.principal)?;
        if a.placement.is_empty() {
            self.admission.abandon(a.ticket).await;
            return Err(AppError::ModelNotFound);
        }
        self.hand_off::<E>(HandOff {
            ticket: a.ticket,
            op: a.op,
            owner,
            key,
            deployment: a.deployment,
            placement: a.placement,
            reference: a.reference,
            metadata: a.metadata,
            window: a.window,
            tokens: a.tokens,
            child_of: None,
        })
        .await
    }

    /// Goes on with a job that waits in `awaiting_input` (§8.18.6.8 item 3): the bound of the next
    /// phase is added to the operation's and the job returns to `running` in one ledger
    /// transaction, and only then does the provider get the client's input. A refusal of the
    /// budget leaves the job waiting and sends nothing. A provider that refuses the input gets
    /// the job back in `awaiting_input` with the deadline it had.
    pub(crate) async fn continue_job<E: JobEndpoint>(
        &self,
        endpoint: &E,
        c: Continuation<'_, E>,
    ) -> Result<(), AppError> {
        let target = c.open.target();
        let submit = endpoint.submit(&target, c.req);
        self.continue_with(c.principal, c.row, c.phase, submit)
            .await
            .map(drop)
    }

    /// [`AsyncJobService::continue_job`] for a provider call that answers with more than a job
    /// reference (the stream of a continued run): `submit` is built by the caller but sent only
    /// after the bound of the next phase is held, and its answer is returned.
    pub(crate) async fn continue_with<T>(
        &self,
        principal: &Principal,
        row: &AsyncJobRow,
        phase: Result<UpperBound, Unboundable>,
        submit: BoxFuture<'_, Result<T, UpstreamError>>,
    ) -> Result<T, AppError> {
        let phase =
            phase.map_err(|reason| AppError::Admission(AdmissionFailure::Unboundable(reason)))?;
        let waiting = parked(row).ok_or(AppError::Internal(
            "a job that waits for input has no stop bound",
        ))?;
        self.admission
            .gate(principal, AdmissionShape::CALL)
            .await
            .map_err(AppError::Admission)?;
        self.admission
            .count_request(principal, AdmissionShape::COUNT_TOKENS)
            .await
            .map_err(AppError::Admission)?;
        let generation = self
            .admission
            .continue_async_job(
                principal,
                row.operation,
                &row.job,
                phase,
                deadline::at(row.kind, self.clock.now(), Duration::ZERO),
                self.cfg.first_poll_in,
            )
            .await
            .map_err(AppError::Admission)?;
        let error = match submit.await {
            Ok(answer) => return Ok(answer),
            Err(error) => error,
        };
        tracing::warn!(event = "job_continue_refused", job = %row.job, class = ?error.class,
            status = ?error.status);
        match self
            .repo
            .revert_continue(&row.job, generation, waiting)
            .await
        {
            Ok(true) => {}
            Ok(false) => tracing::info!(event = "job_continue_superseded", job = %row.job),
            Err(store) => tracing::error!(event = "job_continue_not_reverted", job = %row.job,
                error = %store),
        }
        Err(AppError::Upstream(error))
    }

    /// The job a streamed run is recorded as (§8.18.6.8 item 6): the row its client reads the run
    /// by, with the provider reference sealed under the job id. The settlement transaction or the
    /// hand-off writes it; nothing is written here.
    pub(crate) async fn streamed_run(
        &self,
        spec: StreamedRunSpec<'_>,
        provider_status: &str,
    ) -> Result<StreamedRun, AppError> {
        let sealed = self
            .access
            .seal(spec.owner.team, &spec.job, spec.reference)
            .await?;
        Ok(StreamedRun {
            job: NewAsyncJob {
                job: spec.job,
                internal_id: spec.internal_id,
                kind: JobKind::AssistantsRun,
                owner: spec.owner,
                key: spec.key,
                deployment: spec.deployment,
                placement: vec![spec.group],
                metadata: spec.metadata,
                provider_job_ref: sealed,
                parent: None,
                binding: None,
                deadline_at: deadline::at(JobKind::AssistantsRun, self.clock.now(), Duration::ZERO),
                first_poll_in: self.cfg.first_poll_in,
            },
            provider_status: sanitize_status(provider_status),
        })
    }

    /// When the wait of a run that stopped for input now ends: the ttl, or the provider's own expiry
    /// when that comes first.
    pub(crate) fn input_deadline(&self, expires_at: Option<Timestamp>) -> Timestamp {
        self.cfg.abandon_at(self.clock.now(), expires_at)
    }

    /// A new id for a run a stream starts: the job id the client will know the run by.
    pub(crate) fn new_run_id(&self) -> Result<(ManagedId, ulid::Ulid), AppError> {
        let job = ManagedId::generate("run", self.ids.ulid())
            .map_err(|_| AppError::Internal("a job id could not be generated"))?;
        Ok((job, self.ids.ulid()))
    }

    async fn hand_off<E: JobEndpoint>(&self, h: HandOff<'_>) -> Result<ManagedId, AppError> {
        let job = ManagedId::generate(E::PREFIX, self.ids.ulid())
            .map_err(|_| AppError::Internal("a job id could not be generated"))?;
        let sealed = match self.access.seal(h.owner.team, &job, h.reference).await {
            Ok(sealed) => sealed,
            Err(error) => {
                self.admission.abandon(h.ticket).await;
                return Err(error);
            }
        };
        let (parent, binding) = match &h.child_of {
            None => (None, None),
            Some(child) => {
                let paired = crate::resources::misc::pair(
                    &child.parent_provider,
                    &ProviderResourceRef::new(h.reference.expose()),
                );
                match self
                    .access
                    .seal_derived(h.owner.team, &job, h.deployment, &paired)
                    .await
                {
                    Ok(sealed) => (Some(child.parent.clone()), Some(sealed)),
                    Err(error) => {
                        self.admission.abandon(h.ticket).await;
                        return Err(error);
                    }
                }
            }
        };
        let now = self.clock.now();
        let new = NewAsyncJob {
            job,
            internal_id: self.ids.ulid(),
            kind: E::KIND,
            owner: h.owner,
            key: h.key,
            deployment: h.deployment,
            placement: h.placement,
            metadata: h.metadata,
            provider_job_ref: sealed,
            parent,
            binding,
            deadline_at: deadline::at(E::KIND, now, h.window),
            first_poll_in: self.cfg.first_poll_in,
        };
        self.admission
            .accept_async(h.ticket, h.op, new, h.tokens)
            .await
            .map_err(AppError::Admission)
    }

    /// Settles an operation whose submission did not start a job.
    async fn settle_refusal<E: JobEndpoint>(
        &self,
        mut ticket: crate::admission::Ticket,
        op: OperationId,
        deployment: &DeploymentRow,
        end: CallEnd,
        pricing: &Pricing<'_>,
    ) -> Result<(), AppError> {
        ticket.attach(SettleEffect::ReleaseEnqueued { op });
        let detail = service_detail(E::KIND, deployment, Usage::default());
        let item = settle_item_for_end(op, end, detail, pricing)
            .map_err(|_| AppError::Internal("the refused submission cannot be settled"))?;
        settle_with_retries(
            &*self.admission,
            self.cfg.settle_retries,
            ticket,
            vec![item],
            0,
        )
        .await
        .map(drop)
    }

    /// The job `raw` names when the caller may see it, judged on its database row. Every refusal
    /// (not an id of ours, missing, another kind, another team or owner, deleted) is one `NotFound`.
    async fn visible(
        &self,
        raw: &str,
        kind: JobKind,
        principal: &Principal,
    ) -> Result<AsyncJobRow, AppError> {
        let id = ManagedId::parse(raw).map_err(|_| AppError::NotFound)?;
        let row = self
            .repo
            .get(&id)
            .await
            .map_err(job_store_error)?
            .filter(|row| row.kind == kind)
            .ok_or(AppError::NotFound)?;
        match visible(&viewer_of(principal), &row.owner, row.resource_state, false) {
            Access::Granted if client_visible(row.resource_state) => Ok(row),
            Access::Granted | Access::NotFound => Err(AppError::NotFound),
        }
    }

    /// The job `raw` names when the caller may see it, with its provider side opened: the source of
    /// a remix, an edit or an extension, and the content of a video, are read through it.
    pub(crate) async fn opened(
        &self,
        kind: JobKind,
        raw: &str,
        principal: &Principal,
    ) -> Result<(AsyncJobRow, OpenJob), AppError> {
        let row = self.visible(raw, kind, principal).await?;
        let open = self.access.open(&row).await?;
        Ok((row, open))
    }

    /// The job and what its provider says of it now. A terminal answer only wakes the poller:
    /// the request never settles anything.
    pub async fn get<E: JobEndpoint>(
        &self,
        endpoint: &E,
        raw: &str,
        principal: &Principal,
    ) -> Result<JobView<E::Status>, AppError> {
        let row = self.visible(raw, E::KIND, principal).await?;
        let live = self.observe(endpoint, &row).await;
        Ok(JobView { row, live })
    }

    async fn observe<E: JobEndpoint>(&self, endpoint: &E, row: &AsyncJobRow) -> Option<E::Status> {
        if !matches!(
            row.state,
            AsyncJobState::Running
                | AsyncJobState::AwaitingInput
                | AsyncJobState::Cancelling
                | AsyncJobState::Finalizing
        ) {
            return None;
        }
        let open = match self.access.open(row).await {
            Ok(open) => open,
            Err(error) => {
                tracing::warn!(event = "job_read_unavailable", job = %row.job, %error);
                return None;
            }
        };
        match endpoint.poll(&open.target(), &open.reference).await {
            Ok(JobPoll::Running(status)) => Some(status),
            Ok(JobPoll::Terminal(status, _)) => {
                if let Err(error) = self.repo.wake(&row.job).await {
                    tracing::warn!(event = "job_wake_failed", job = %row.job, %error);
                }
                Some(status)
            }
            Ok(JobPoll::NotFound) => None,
            Err(error) => {
                tracing::warn!(event = "job_read_failed", job = %row.job, class = ?error.class,
                    status = ?error.status);
                None
            }
        }
    }

    /// Records the request to cancel (idempotent) and returns at once: the poller calls the
    /// provider. A job whose provider side has ended answers `JobNotCancellable`.
    pub async fn cancel(
        &self,
        kind: JobKind,
        raw: &str,
        principal: &Principal,
    ) -> Result<AsyncJobRow, AppError> {
        let row = self.visible(raw, kind, principal).await?;
        match self
            .repo
            .request_cancel(&row.job)
            .await
            .map_err(job_store_error)?
        {
            CancelRequest::NotCancellable => Err(AppError::JobNotCancellable),
            CancelRequest::Requested { .. } => self
                .repo
                .get(&row.job)
                .await
                .map_err(job_store_error)?
                .ok_or(AppError::NotFound),
        }
    }

    /// The finished job, for reading what it produced. A job that has not finished is not ready.
    pub async fn result(
        &self,
        kind: JobKind,
        raw: &str,
        principal: &Principal,
    ) -> Result<AsyncJobRow, AppError> {
        let row = self.visible(raw, kind, principal).await?;
        if row.state == AsyncJobState::Finished {
            Ok(row)
        } else {
            Err(AppError::ResourceNotReady)
        }
    }

    /// Deletes a job that is over: it is hidden at once, like any managed resource. A job that is
    /// still running is not deleted, it is cancelled first.
    pub async fn delete(
        &self,
        kind: JobKind,
        raw: &str,
        principal: &Principal,
    ) -> Result<(), AppError> {
        let row = self.visible(raw, kind, principal).await?;
        if matches!(
            row.state,
            AsyncJobState::Running
                | AsyncJobState::AwaitingInput
                | AsyncJobState::Cancelling
                | AsyncJobState::Finalizing
        ) {
            return Err(AppError::ResourceNotReady);
        }
        self.resources.delete(raw, principal).await
    }

    /// A provider's webhook for `job` (OpenAI webhooks and the like): it only makes the job due
    /// for the poller, which asks the provider itself. Nothing in a webhook settles anything, so
    /// a forged callback cannot.
    pub async fn wake(&self, job: &ManagedId) -> Result<bool, AppError> {
        self.repo.wake(job).await.map_err(job_store_error)
    }
}
