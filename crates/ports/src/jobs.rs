//! Leader election and fenced run bookkeeping for background jobs (design §8.16, ADR-020).
//!
//! A job runs only on the instance holding its lock. Every election increments the job's
//! `leader_epoch`; each business transaction of the job first checks that epoch, so a deposed
//! leader that is still executing cannot commit after a newer leader was elected.

use std::fmt;
use std::future::Future;

use litellm_domain::ids::InstanceId;

/// Stable name of a background job; also the key of its lock and of its `job_runs` row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct JobName(pub &'static str);

impl fmt::Display for JobName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

/// Monotonic election counter of one job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LeaderEpoch(pub u64);

impl fmt::Display for LeaderEpoch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// Proof of one election: valid while the lock is held and `epoch` is still current.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeaderLease {
    pub job: JobName,
    pub epoch: LeaderEpoch,
    pub instance: InstanceId,
    /// `job_runs.last_started_at` as read by the election: the previous leader's last start, so
    /// periodic schedules survive failovers and rollouts.
    pub last_started: Option<jiff::Timestamp>,
}

/// Failure of election, fencing, run bookkeeping or a job body.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum JobError {
    /// A newer leader was elected; the caller's transaction must roll back.
    #[error("leader epoch {mine} is stale, the current epoch is {current}")]
    Fenced {
        mine: LeaderEpoch,
        current: LeaderEpoch,
    },
    /// The lock session died; every lease obtained on it is void.
    #[error("job lock connection lost")]
    LockLost,
    #[error("database error: {0}")]
    Db(String),
    /// A job body failure; displayed verbatim (it is stored as `job_runs.last_error`).
    #[error("{0}")]
    Job(String),
}

/// Per-job leader election on one lock session of this instance.
pub trait JobLock: Send + Sync {
    /// Takes the job's lock without waiting and, when it is free, starts a new epoch.
    fn try_acquire(
        &self,
        job: JobName,
    ) -> impl Future<Output = Result<Option<LeaderLease>, JobError>> + Send;

    /// Gives the job's lock up; a lease whose session is already gone is a no-op.
    fn release(&self, lease: &LeaderLease) -> impl Future<Output = Result<(), JobError>> + Send;

    /// `true` once the lock session is lost (every lease is void); back to `false` when a later
    /// `try_acquire` opened a new session.
    fn lost(&self) -> tokio::sync::watch::Receiver<bool>;
}

/// `job_runs` bookkeeping; every write is fenced by the lease's epoch.
pub trait JobRunRepo: Send + Sync {
    fn record_start(
        &self,
        lease: &LeaderLease,
    ) -> impl Future<Output = Result<(), JobError>> + Send;

    fn record_success(
        &self,
        lease: &LeaderLease,
    ) -> impl Future<Output = Result<(), JobError>> + Send;

    fn record_failure(
        &self,
        lease: &LeaderLease,
        error: &str,
    ) -> impl Future<Output = Result<(), JobError>> + Send;
}
