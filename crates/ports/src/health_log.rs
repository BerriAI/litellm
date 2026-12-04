//! The history of deployment health checks (design §8.26.6; plan P10 Task 21): one row per active
//! probe, manual check or circuit transition.

use std::future::Future;

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_domain::ids::{DeploymentId, InstanceId, ModelGroupId};

/// What produced a health check row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CheckSource {
    Probe,
    Manual,
    Circuit,
}

impl CheckSource {
    pub fn name(self) -> &'static str {
        match self {
            CheckSource::Probe => "probe",
            CheckSource::Manual => "manual",
            CheckSource::Circuit => "circuit",
        }
    }

    pub fn parse(name: &str) -> Option<CheckSource> {
        [
            CheckSource::Probe,
            CheckSource::Manual,
            CheckSource::Circuit,
        ]
        .into_iter()
        .find(|source| source.name() == name)
    }
}

/// Longest `error_message` a row keeps, in bytes.
pub const MAX_ERROR_MESSAGE_BYTES: usize = 512;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HealthCheckEntry {
    pub deployment_id: DeploymentId,
    pub model_group_id: Option<ModelGroupId>,
    pub checked_at: Timestamp,
    pub source: CheckSource,
    pub status: String,
    pub latency_ms: Option<u32>,
    pub error_class: Option<String>,
    /// Already redacted and bounded by the caller.
    pub error_message: Option<String>,
    pub checked_by: Option<String>,
    pub instance_id: Option<InstanceId>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum HealthLogError {
    #[error("the health check log is unavailable")]
    Unavailable,
}

/// Writes health check rows, best effort: a failure is the caller's WARN, never a changed probe
/// or breaker result.
pub trait HealthCheckLog: Send + Sync {
    fn record(&self, e: HealthCheckEntry) -> BoxFuture<'_, Result<(), HealthLogError>>;
}

/// A page of the history of one deployment, newest first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HealthHistoryQuery {
    pub deployment: DeploymentId,
    pub source: Option<CheckSource>,
    pub from: Option<Timestamp>,
    pub to: Option<Timestamp>,
    /// Rows strictly older than this `(checked_at, check id)` position.
    pub after: Option<(Timestamp, String)>,
    pub limit: u32,
}

/// A stored row with its id, which is the cursor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredHealthCheck {
    pub check_id: String,
    pub entry: HealthCheckEntry,
}

/// Reads of the health check history and the deployments they belong to.
pub trait HealthCheckReads: Send + Sync {
    fn history(
        &self,
        q: &HealthHistoryQuery,
    ) -> impl Future<Output = Result<Vec<StoredHealthCheck>, HealthLogError>> + Send;

    /// The most recent row of each live deployment owned by one of `orgs` (`None`: every
    /// deployment, global ones included).
    fn latest(
        &self,
        orgs: Option<Vec<litellm_domain::ids::OrgId>>,
    ) -> impl Future<Output = Result<Vec<StoredHealthCheck>, HealthLogError>> + Send;

    /// The organization and model group of a live deployment, `None` when it does not exist.
    fn deployment(
        &self,
        id: DeploymentId,
    ) -> impl Future<Output = Result<Option<DeploymentFacts>, HealthLogError>> + Send;
}

/// What a health check needs to know about a deployment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeploymentFacts {
    pub id: DeploymentId,
    pub org: Option<litellm_domain::ids::OrgId>,
    pub model_group: ModelGroupId,
    pub provider: String,
    /// The endpoint of a K8s Service deployment; `None` for a URL endpoint.
    pub k8s: Option<litellm_domain::router::policy::K8sEndpoint>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ManualCheckError {
    /// No live deployment of that id is known to this instance's configuration.
    #[error("deployment not found")]
    NotFound,
    /// What a check needs is missing (adapter, credentials, price, system team); nothing was sent.
    #[error("the deployment cannot be checked: {0}")]
    Unprepared(String),
    /// The call could not be admitted or accounted; nothing was sent or the ledger refused.
    #[error("the check could not be accounted: {0}")]
    Failed(String),
}

/// Runs one real call against a deployment now, billed to the system team of its owner, and
/// records the result as a `manual` health check row.
pub trait DeploymentProbe: Send + Sync {
    fn check(
        &self,
        deployment: DeploymentId,
        requested_by: String,
    ) -> BoxFuture<'_, Result<HealthCheckEntry, ManualCheckError>>;
}

/// The once-per-window rule of manual checks, decided atomically in a store every instance
/// shares, so no two instances start a check of one deployment inside one window.
pub trait ManualCheckGate: Send + Sync {
    /// `None` when the caller now holds the window (and a check may start); otherwise the whole
    /// seconds, at least 1, until the window ends. A store that cannot answer is an error: the
    /// check is not started.
    fn try_acquire(
        &self,
        deployment: DeploymentId,
        window: jiff::SignedDuration,
    ) -> impl Future<Output = Result<Option<u64>, HealthLogError>> + Send;
}
