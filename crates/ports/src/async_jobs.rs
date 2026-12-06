//! Asynchronous provider jobs (design §8.18.6): the rows, the polling claim and the fenced
//! writes of the poller. The provider job reference crosses this port only as bytes the
//! application layer sealed under the team data key.

use std::time::Duration;

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::ids::{
    ApiKeyId, DeploymentId, InstanceId, ModelGroupId, OperationId, RequestId,
};
use litellm_domain::jobs::JobKind;
use litellm_domain::managed::ManagedId;
use litellm_domain::money::Money;
use litellm_domain::responses::Owner;
use litellm_domain::state::async_job::{AsyncJobEvent, AsyncJobState};
use litellm_domain::state::managed_resource::ResourceState;
use serde_json::Value;
use ulid::Ulid;

use crate::resources::NewResource;
use crate::responses::SealedBytes;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum JobStoreError {
    #[error("job storage failed: {0}")]
    Db(String),
    #[error("stored job data is unreadable: {0}")]
    Corrupt(String),
    #[error("invalid job transition: {event} from {from}")]
    InvalidTransition {
        from: &'static str,
        event: &'static str,
    },
}

/// A job the provider accepted, as it enters the ledger: the managed resource that carries the
/// job's id and ownership, and the job row. The resource is written `active`, so a job whose
/// submission failed never leaves a row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewAsyncJob {
    pub job: ManagedId,
    pub internal_id: Ulid,
    pub kind: JobKind,
    pub owner: Owner,
    pub key: ApiKeyId,
    pub deployment: DeploymentId,
    pub placement: Vec<ModelGroupId>,
    pub metadata: Value,
    pub provider_job_ref: SealedBytes,
    /// The resource the job is a child of (an eval run under its eval), and the sealed provider
    /// reference of the job's binding on `deployment` that makes the resource readable like
    /// any other child.
    pub parent: Option<ManagedId>,
    pub binding: Option<SealedBytes>,
    pub deadline_at: Timestamp,
    /// The wait, from the database clock, before the first poll.
    pub first_poll_in: Duration,
}

/// The run a streamed call produced, as the job row its client reads it by: the job as a client
/// sees it, and the provider status the stream ended with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamedRun {
    pub job: NewAsyncJob,
    pub provider_status: String,
}

/// A resource a finished job produced (an output file, a result model): written `active` with its
/// one binding in the transaction that finishes the job, with the job as parent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewDerivedResource {
    pub resource: NewResource,
    pub deployment: DeploymentId,
    pub provider_ref: SealedBytes,
}

/// What a job is billed under, as its operation stores it: the prices of its settlement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OperationFacts {
    pub operation: OperationId,
    pub event_at: Timestamp,
    pub price_version: PriceVersion,
    pub provider: Option<String>,
    /// What the operation reserves now: the sum of the bounds of its phases.
    pub reserved: Money,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsyncJobRow {
    pub job: ManagedId,
    /// The instant the job's operation was priced at, where every phase bound and the settlement
    /// resolve the cost adjustment; `None` for an operation admitted before it was recorded (it
    /// settles at its `event_at`).
    pub priced_at: Option<Timestamp>,
    /// The price version the job's operation was admitted under, which every later phase is
    /// bounded and settled under; `None` when the operation row is gone.
    pub price_version: Option<PriceVersion>,
    pub internal_id: Ulid,
    pub kind: JobKind,
    pub operation: OperationId,
    pub owner: Owner,
    pub key: ApiKeyId,
    pub deployment: DeploymentId,
    /// The state of the managed resource that carries the job's id: a deleted job is gone for
    /// clients whatever its provider says.
    pub resource_state: ResourceState,
    /// What the creation recorded of the job (the facts its settlement is judged by).
    pub metadata: Value,
    pub state: AsyncJobState,
    pub provider_status: Option<String>,
    pub provider_job_ref: Option<SealedBytes>,
    pub next_poll_at: Option<Timestamp>,
    pub poll_generation: u64,
    pub deadline_at: Timestamp,
    pub cancel_requested_at: Option<Timestamp>,
    pub last_error: Option<String>,
    pub created_at: Timestamp,
    pub finalized_at: Option<Timestamp>,
}

/// A job a poller claimed. Every write of the claim carries `row.poll_generation`: a later claim
/// of the same job raises it, and the writes of the earlier holder are refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClaimedJob {
    pub row: AsyncJobRow,
    pub facts: OperationFacts,
    /// The gateway request that submitted the job (its operation's `request_id`): every provider
    /// call of a poll runs within it, so the polls of a job are recorded with its submit.
    pub request: RequestId,
}

/// What a client's cancel found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CancelRequest {
    /// The request was recorded now, or already was: asking again changes nothing.
    Requested { already: bool },
    /// The provider job has ended or the job is past cancelling.
    NotCancellable,
}

/// What a fenced write did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Write {
    /// The job moved to the state, which may be the one it was in.
    Applied(AsyncJobState),
    /// The claim was superseded: the job is at `current`, nothing was written.
    Stale { current: u64 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LastError {
    Keep,
    Clear,
    /// A client-safe text.
    Set(String),
}

/// A run the provider stopped for input only the client can give, as the poller records it: the
/// job waits in `awaiting_input` and is next due at `abandon_at`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Park {
    pub provider_status: String,
    pub abandon_at: Timestamp,
    /// What the operation reserves at the stop: the charge of a run that is never continued.
    pub stop_bound: Money,
    /// The usage the provider reported at the stop, kept to judge the usage of the end by.
    pub observed_usage: Option<Value>,
}

/// One state change of a claimed job that has no ledger consequence: the events the ledger does
/// not need to hear of.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Advance {
    pub event: AsyncJobEvent,
    pub provider_status: Option<String>,
    pub next_poll_in: Duration,
    pub last_error: LastError,
}

pub trait AsyncJobRepo: Send + Sync {
    fn get<'a>(
        &'a self,
        id: &'a ManagedId,
    ) -> BoxFuture<'a, Result<Option<AsyncJobRow>, JobStoreError>>;

    /// Claims up to `limit` jobs due for a poll, earliest first, skipping rows another instance
    /// holds: each claimed row's generation is raised by one and its lease runs `lease` from the
    /// database clock. A job is due when its `next_poll_at` has passed and no lease is current.
    fn claim(
        &self,
        owner: InstanceId,
        limit: u32,
        lease: Duration,
    ) -> BoxFuture<'_, Result<Vec<ClaimedJob>, JobStoreError>>;

    /// Records the client's cancel request (idempotent) and makes the job due at once.
    fn request_cancel<'a>(
        &'a self,
        id: &'a ManagedId,
    ) -> BoxFuture<'a, Result<CancelRequest, JobStoreError>>;

    /// Makes a job that is still being polled due at once; false when it is not.
    fn wake<'a>(&'a self, id: &'a ManagedId) -> BoxFuture<'a, Result<bool, JobStoreError>>;

    /// Applies `advance.event` to the job's state, which the domain whitelist must allow and
    /// which carries no ledger consequence (`PollRunning`, `CancelRequested`, `PollTerminal`,
    /// `FinalizeFailed`); the write is fenced by the claim's generation.
    fn advance<'a>(
        &'a self,
        claim: &'a ClaimedJob,
        advance: Advance,
    ) -> BoxFuture<'a, Result<Write, JobStoreError>>;

    /// Moves a running job to `awaiting_input` (`InputRequired`), due at `park.abandon_at`, and
    /// records the stop bound and the observed usage in the job metadata; fenced by the claim.
    fn park<'a>(
        &'a self,
        claim: &'a ClaimedJob,
        park: Park,
    ) -> BoxFuture<'a, Result<Write, JobStoreError>>;

    /// Puts a job whose continuation the provider refused back to `awaiting_input` as `park` had
    /// left it (its end of the wait and its stop bound, which the continuation
    /// cleared), when it still is at `generation`, the one the continuation gave it; false when a
    /// poller has claimed it since.
    fn revert_continue<'a>(
        &'a self,
        id: &'a ManagedId,
        generation: u64,
        park: Park,
    ) -> BoxFuture<'a, Result<bool, JobStoreError>>;

    /// Sets the next poll and the last error without changing the state, fenced by the claim.
    fn reschedule<'a>(
        &'a self,
        claim: &'a ClaimedJob,
        next_poll_in: Duration,
        last_error: LastError,
    ) -> BoxFuture<'a, Result<Write, JobStoreError>>;

    /// A job that timed out or was lost, finished by the evidence that settled its operation:
    /// the state moves to `finished`, the derived resources are registered, fenced by the claim.
    fn finish_late<'a>(
        &'a self,
        claim: &'a ClaimedJob,
        provider_status: String,
        derived: Vec<NewDerivedResource>,
    ) -> BoxFuture<'a, Result<Write, JobStoreError>>;
}

/// How one poll of an upstream job turned out, as the `litellm_async_job_poll_total` metric counts
/// it. A closed set: nothing a provider or a tenant chooses becomes a label.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PollOutcome {
    Running,
    Terminal,
    NotFound,
    Error,
}

impl PollOutcome {
    pub fn label(self) -> &'static str {
        match self {
            PollOutcome::Running => "running",
            PollOutcome::Terminal => "terminal",
            PollOutcome::NotFound => "not_found",
            PollOutcome::Error => "error",
        }
    }
}

/// Where the poller reports each poll it makes.
pub trait JobMetrics: Send + Sync {
    fn poll(&self, kind: JobKind, outcome: PollOutcome);
}
