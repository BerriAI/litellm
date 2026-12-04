//! Leader-elected background jobs (design §8.16).

pub mod async_jobs;
pub mod batches;
pub mod executed_batch;
pub mod fine_tuning;
mod metrics;
pub mod poll;
pub mod runs;
mod scheduler;
pub mod video;

use std::fmt;
use std::future::Future;
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::router::policy::Endpoint;
use litellm_ports::catalog::CatalogStoreError;
use litellm_ports::config::{DeploymentRow, GroupSettings, ModelGroupRow};
use litellm_ports::idempotency::IdempotencyRepo;
use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use litellm_ports::keys::KeyError;
use litellm_ports::license::LicenseRepoError;
use litellm_ports::ops::RegistryError;
use litellm_ports::secrets::{DekRepoError, KekStoreError};

pub use metrics::JobMetricsSource;
pub use scheduler::JobScheduler;

use crate::config::Snapshot;

/// When a led job runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Schedule {
    /// Once the period has passed since the previous start.
    Every(Duration),
    /// Again as soon as the previous run finished.
    Continuous,
    /// Once a day at this UTC time: a newly elected leader runs at the first occurrence after the
    /// previous start recorded by any leader (at once when that has passed) or, with none
    /// recorded, at the next occurrence ([`align_daily`]); each run schedules the next one at
    /// the next occurrence after it starts.
    DailyAt(jiff::civil::Time),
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

/// Why one run of a led job failed: its lease was fenced (a deposed leader gives the lease up;
/// not a job failure) or the work failed.
pub(crate) enum RunFailure {
    Fenced(JobError),
    Failed(String),
}

impl RunFailure {
    pub(crate) fn failed(reason: impl fmt::Display) -> RunFailure {
        RunFailure::Failed(reason.to_string())
    }

    /// The run's result for the scheduler: a fenced run passes its error through; a failure is
    /// logged at ERROR as `event` and returned as `JobError::Job("<event>: <reason>")`.
    pub(crate) fn into_job_error(self, event: &'static str) -> JobError {
        match self {
            RunFailure::Fenced(fenced) => fenced,
            RunFailure::Failed(reason) => {
                tracing::error!(event, %reason);
                JobError::Job(format!("{event}: {reason}"))
            }
        }
    }
}

impl From<CatalogStoreError> for RunFailure {
    fn from(error: CatalogStoreError) -> Self {
        match error {
            CatalogStoreError::Fenced(fenced @ JobError::Fenced { .. }) => Self::Fenced(fenced),
            other => Self::failed(other),
        }
    }
}

impl From<KekStoreError> for RunFailure {
    fn from(error: KekStoreError) -> Self {
        match error {
            KekStoreError::Fenced(fenced @ JobError::Fenced { .. }) => Self::Fenced(fenced),
            other => Self::failed(other),
        }
    }
}

impl From<DekRepoError> for RunFailure {
    fn from(error: DekRepoError) -> Self {
        match error {
            DekRepoError::Fenced(fenced @ JobError::Fenced { .. }) => Self::Fenced(fenced),
            other => Self::failed(other),
        }
    }
}

impl From<RegistryError> for RunFailure {
    fn from(error: RegistryError) -> Self {
        match error {
            RegistryError::Fenced(fenced @ JobError::Fenced { .. }) => Self::Fenced(fenced),
            other => Self::failed(other),
        }
    }
}

impl From<LicenseRepoError> for RunFailure {
    fn from(error: LicenseRepoError) -> Self {
        match error {
            LicenseRepoError::Fenced { mine, current } => {
                Self::Fenced(JobError::Fenced { mine, current })
            }
            other => Self::failed(other),
        }
    }
}

const IDEMPOTENCY_CLEANUP: JobName = JobName("idempotency_cleanup");
const IDEMPOTENCY_CLEANUP_PERIOD: Duration = Duration::from_secs(3600);

/// Deletes expired idempotency records hourly (design §8.16, D28; leader-elected, admin only).
#[derive(Debug, Clone)]
pub struct IdempotencyCleanup<I> {
    pub repo: I,
}

impl<I: IdempotencyRepo> Job for IdempotencyCleanup<I> {
    fn name(&self) -> JobName {
        IDEMPOTENCY_CLEANUP
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(IDEMPOTENCY_CLEANUP_PERIOD)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        match self.repo.delete_expired(lease).await {
            Ok(deleted) => {
                if deleted > 0 {
                    tracing::info!(event = "idempotency_cleanup", deleted);
                }
                Ok(())
            }
            Err(KeyError::Fenced(fenced)) => Err(fenced),
            Err(error) => {
                Err(RunFailure::failed(error).into_job_error("idempotency_cleanup_failed"))
            }
        }
    }
}

mod archive;
mod partitions;

pub use archive::{BillingArchive, DEFAULT_ARCHIVE_BATCH, fence_age};
pub use partitions::{
    DAY_PARTITIONS_AHEAD, DEFAULT_AHEAD_MONTHS, DEFAULT_MONTH_MARGIN, DEFAULT_RETENTION_MONTHS,
    PartitionMaintenance, partitions_ahead,
};

mod backfill;

pub use backfill::PriceBackfill;

// Key lifecycle and PTU fixed-cost accrual (design §8.16; plan Task 22).
mod key_lifecycle;
mod ptu;

pub use key_lifecycle::KeyLifecycle;
pub use ptu::{DEFAULT_PTU_LOOKBACK_DAYS, PtuAccrual, PtuConfigError, check_lookback};

// Model discovery and active probing (design §8.4.2.4, §8.3, §8.16; plan Task 32).
mod discovery;
mod probe;

pub use discovery::{
    DISCOVERY_PERIOD, MAX_MODEL_ID_BYTES, MAX_MODELS_PER_DEPLOYMENT, ModelDiscovery,
    SanitizedModels, sanitize_listed,
};
pub use probe::{ActiveProbe, PROBE_TICK, ProbeServices};

mod model_info_refresh;

pub use model_info_refresh::{MODEL_INFO_PERIOD, ModelInfoCache, ModelInfoRefresh, RefreshReport};

mod oauth_refresh;

pub use oauth_refresh::OauthRefreshJob;

mod platform_retention;

pub use platform_retention::{PlatformRetention, PlatformRetentionDays};

mod shadow_eval_close;

pub use shadow_eval_close::ShadowEvalCloseJob;

/// One enabled deployment of an available model group of the snapshot, as the jobs that call
/// upstream see it.
struct Target<'a> {
    group: &'a ModelGroupRow,
    settings: &'a GroupSettings,
    deployment: &'a DeploymentRow,
}

impl Target<'_> {
    /// The URL a call is made against: the base URL, or the Service URL of a K8s endpoint.
    fn base_url(&self) -> Option<url::Url> {
        match &self.deployment.endpoint {
            Endpoint::Url { base_url } => Some(base_url.clone()),
            Endpoint::K8sService(service) => service.service_url().ok(),
        }
    }
}

fn scope_targets<'a>(
    groups: &'a [ModelGroupRow],
    deployments: &'a [DeploymentRow],
) -> impl Iterator<Item = Target<'a>> {
    groups
        .iter()
        .filter_map(|group| Some((group, group.settings.as_ref()?)))
        .flat_map(move |(group, settings)| {
            deployments
                .iter()
                .filter(move |deployment| {
                    deployment.enabled && deployment.model_group_id == group.id
                })
                .map(move |deployment| Target {
                    group,
                    settings,
                    deployment,
                })
        })
}

/// Every enabled deployment of every available group, gateway-wide and organization-private.
fn targets(snapshot: &Snapshot) -> Vec<Target<'_>> {
    let global = scope_targets(&snapshot.global.model_groups, &snapshot.global.deployments);
    let private = snapshot
        .orgs
        .values()
        .flat_map(|org| scope_targets(&org.model_groups, &org.deployments));
    global.chain(private).collect()
}

const DAY_NANOS: i128 = 86_400 * 1_000_000_000;

/// Time from `now` until the next `at` (UTC) strictly after it: `now` exactly at `at` waits a
/// whole day. A [`Schedule::DailyAt`] job's first run waits this long; `job_runs.last_started`
/// keeps later leaders on the same daily slot.
pub fn align_daily(now: jiff::Timestamp, at: jiff::civil::Time) -> Duration {
    let target =
        (i128::from(at.hour()) * 3600 + i128::from(at.minute()) * 60 + i128::from(at.second()))
            * 1_000_000_000
            + i128::from(at.subsec_nanosecond());
    let into_day = now.as_nanosecond().rem_euclid(DAY_NANOS);
    let wait = match (target - into_day).rem_euclid(DAY_NANOS) {
        0 => DAY_NANOS,
        wait => wait,
    };
    // `wait` is in (0, DAY_NANOS], so the conversion never saturates.
    Duration::from_nanos(u64::try_from(wait).unwrap_or(u64::MAX))
}
