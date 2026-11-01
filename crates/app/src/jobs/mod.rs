//! Leader-elected background jobs (design §8.16).

mod scheduler;

use std::future::Future;
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_ports::jobs::{JobError, JobName, LeaderLease};

pub use scheduler::JobScheduler;

/// When a led job runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Schedule {
    /// Once the period has passed since the previous start.
    Every(Duration),
    /// Again as soon as the previous run finished.
    Continuous,
}

/// A background job that runs only on the instance leading it.
pub trait Job: Send + Sync {
    fn name(&self) -> JobName;

    fn schedule(&self) -> Schedule;

    /// Elected only by roles that run admin jobs ([`litellm_ports::ops::Role::runs_admin_jobs`]).
    fn admin_only(&self) -> bool;

    /// One run; every business transaction must start with the lease's fence.
    fn run_once(&self, lease: &LeaderLease) -> impl Future<Output = Result<(), JobError>> + Send;
}

/// Object-safe form of [`Job`], implemented for every `Job`.
pub trait DynJob: Send + Sync {
    fn name(&self) -> JobName;

    fn schedule(&self) -> Schedule;

    fn admin_only(&self) -> bool;

    fn run_once<'a>(&'a self, lease: &'a LeaderLease) -> BoxFuture<'a, Result<(), JobError>>;
}

impl<T: Job> DynJob for T {
    fn name(&self) -> JobName {
        Job::name(self)
    }

    fn schedule(&self) -> Schedule {
        Job::schedule(self)
    }

    fn admin_only(&self) -> bool {
        Job::admin_only(self)
    }

    fn run_once<'a>(&'a self, lease: &'a LeaderLease) -> BoxFuture<'a, Result<(), JobError>> {
        Box::pin(Job::run_once(self, lease))
    }
}
