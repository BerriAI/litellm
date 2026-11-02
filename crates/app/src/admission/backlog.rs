//! Uncertain-backlog isolation and contract pauses at admission (design §8.7, §8.2; plan D9, R8).
//!
//! Admission never reads the backlog inside its PostgreSQL transaction: each instance refreshes
//! the blocked `(org, deployment)` pairs, the blocked deployments and the contract-paused
//! deployments every `refresh` and decides in memory, so a block takes effect within one refresh.
//! It is a safety valve, not a financial constraint. Until the first refresh, and while a refresh
//! fails, the last loaded sets apply. Every refresh that finds a blocked pair or deployment
//! records an `uncertain_backlog` alert for it (D9), once per subject and UTC hour per instance
//! (the outbox also deduplicates across instances), written off the refresh and the request path.

use std::collections::BTreeSet;
use std::future::Future;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use arc_swap::ArcSwap;
use litellm_domain::ids::{DeploymentId, OrgId};
use litellm_ports::billing::{AdmissionAlert, BacklogSnapshot, BillingError, BillingRepo};
use tokio::task::{JoinError, JoinSet};
use tokio::time::MissedTickBehavior;
use tokio_util::sync::CancellationToken;

/// Smallest refresh period; `tokio::time::interval` rejects a zero period.
const MIN_REFRESH: Duration = Duration::from_millis(1);
const SECONDS_PER_HOUR: i64 = 3_600;

/// `[billing.backlog]` settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BacklogConfig {
    /// Uncertain operations of one organization on one deployment above which that
    /// organization's admissions to the deployment stop (100 by default).
    pub org_deployment_threshold: u64,
    /// Uncertain operations on one deployment over all organizations above which every
    /// admission to it stops (1000 by default).
    pub platform_deployment_threshold: u64,
    /// How often the sets are reloaded (10 s by default).
    pub refresh: Duration,
}

/// Why an admission was blocked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum BacklogBlocked {
    /// The organization's uncertain backlog on the deployment is over its threshold.
    #[error("billing_backlog_exceeded: the organization's uncertain backlog on this deployment")]
    Org,
    /// The organization's uncertain backlog of operations without a deployment is over its
    /// threshold (E-FR-1 ⑥); only such operations are refused.
    #[error(
        "billing_backlog_exceeded: the organization's uncertain backlog of operations without a deployment"
    )]
    OrgUnplaced,
    /// The deployment's uncertain backlog over all organizations is over the platform threshold.
    #[error("billing_backlog_exceeded: the deployment's uncertain backlog")]
    Platform,
    /// The deployment's hard-budget admissions are paused by a contract overage (R8).
    #[error("deployment_contract_paused")]
    ContractPaused,
}

/// The sets admission decides on.
#[derive(Debug, Default)]
struct Blocked {
    backlog: BacklogSnapshot,
    paused: BTreeSet<DeploymentId>,
}

/// The in-memory admission check, refreshed in the background until `shutdown`.
#[derive(Debug, Clone)]
pub struct BacklogGuard {
    blocked: Arc<ArcSwap<Blocked>>,
}

impl BacklogGuard {
    /// The guard and its refresh task, which the caller runs (and owns) until `shutdown`: its
    /// first refresh runs at once. The task owns the alert writes it starts: on `shutdown` it
    /// waits for them before it returns, and dropping (aborting) it aborts them.
    pub fn new<R>(
        repo: R,
        cfg: BacklogConfig,
        shutdown: CancellationToken,
    ) -> (BacklogGuard, impl Future<Output = ()> + Send + 'static)
    where
        R: BillingRepo + 'static,
    {
        let blocked = Arc::new(ArcSwap::from_pointee(Blocked::default()));
        let refresh = refresh_loop(Arc::new(repo), cfg, Arc::clone(&blocked), shutdown);
        (BacklogGuard { blocked }, refresh)
    }

    /// Whether an admission of `org`'s operations on `deployment` may proceed; `None`: operations
    /// without a deployment, judged by the organization-level backlog (E-FR-1 ⑥). `hard_budget`:
    /// the admission has a scope with a hard budget, the only kind a contract pause stops (R8).
    pub fn check(
        &self,
        org: OrgId,
        deployment: Option<DeploymentId>,
        hard_budget: bool,
    ) -> Result<(), BacklogBlocked> {
        let blocked = self.blocked.load();
        let Some(deployment) = deployment else {
            return if blocked.backlog.blocked_orgs.contains(&org) {
                Err(BacklogBlocked::OrgUnplaced)
            } else {
                Ok(())
            };
        };
        if blocked.backlog.blocked_deployments.contains(&deployment) {
            return Err(BacklogBlocked::Platform);
        }
        if blocked.backlog.blocked_pairs.contains(&(org, deployment)) {
            return Err(BacklogBlocked::Org);
        }
        if hard_budget && blocked.paused.contains(&deployment) {
            return Err(BacklogBlocked::ContractPaused);
        }
        Ok(())
    }
}

async fn refresh_loop<R: BillingRepo + 'static>(
    repo: Arc<R>,
    cfg: BacklogConfig,
    blocked: Arc<ArcSwap<Blocked>>,
    shutdown: CancellationToken,
) {
    let mut ticker = tokio::time::interval(cfg.refresh.max(MIN_REFRESH));
    ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);
    let alerted = Arc::new(Mutex::new(Alerted::default()));
    // Alert writes run off the refresh; dropping the set aborts the ones still running.
    let mut writes = JoinSet::new();
    loop {
        tokio::select! {
            () = shutdown.cancelled() => break,
            _ = ticker.tick() => {}
        }
        while let Some(done) = writes.try_join_next() {
            report_write(done);
        }
        match load(&*repo, &cfg).await {
            Ok(fresh) => {
                let new = lock(&alerted).new_subjects(alerts(&fresh.backlog));
                blocked.store(Arc::new(fresh));
                if !new.is_empty() {
                    writes.spawn(write_alerts(Arc::clone(&repo), Arc::clone(&alerted), new));
                }
            }
            Err(error) => tracing::warn!(event = "billing_backlog_refresh_failed", %error),
        }
    }
    while let Some(done) = writes.join_next().await {
        report_write(done);
    }
}

/// Logs an alert write task that panicked.
fn report_write(done: Result<(), JoinError>) {
    if let Err(error) = done {
        tracing::error!(event = "uncertain_backlog_alert_task_failed", %error);
    }
}

/// The subjects alerted by this instance in the current UTC hour (S3): each is written once per
/// hour, off the refresh (the outbox dedup still holds across instances).
#[derive(Debug, Default)]
struct Alerted {
    hour: i64,
    subjects: BTreeSet<AdmissionAlert>,
}

impl Alerted {
    /// The alerts of `alerts` not yet written this hour, now recorded as written.
    fn new_subjects(&mut self, alerts: Vec<AdmissionAlert>) -> Vec<AdmissionAlert> {
        let hour = jiff::Timestamp::now()
            .as_second()
            .div_euclid(SECONDS_PER_HOUR);
        if self.hour != hour {
            self.hour = hour;
            self.subjects.clear();
        }
        alerts
            .into_iter()
            .filter(|alert| self.subjects.insert(*alert))
            .collect()
    }
}

fn lock(alerted: &Mutex<Alerted>) -> MutexGuard<'_, Alerted> {
    alerted.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Writes `alerts`; a failed one is forgotten so the next refresh retries it.
async fn write_alerts<R: BillingRepo>(
    repo: Arc<R>,
    alerted: Arc<Mutex<Alerted>>,
    alerts: Vec<AdmissionAlert>,
) {
    for alert in alerts {
        if let Err(error) = repo.alert(alert).await {
            tracing::warn!(event = "uncertain_backlog_alert_failed", %error);
            lock(&alerted).subjects.remove(&alert);
        }
    }
}

/// One `uncertain_backlog` alert per blocked deployment, per blocked `(org, deployment)` and per
/// organization blocked by its organization-level backlog.
fn alerts(backlog: &BacklogSnapshot) -> Vec<AdmissionAlert> {
    let orgs = backlog
        .blocked_orgs
        .iter()
        .map(|org| AdmissionAlert::UncertainBacklogOrg { org: *org });
    let platform =
        backlog
            .blocked_deployments
            .iter()
            .map(|deployment| AdmissionAlert::UncertainBacklog {
                org: None,
                deployment: *deployment,
            });
    let pairs =
        backlog
            .blocked_pairs
            .iter()
            .map(|(org, deployment)| AdmissionAlert::UncertainBacklog {
                org: Some(*org),
                deployment: *deployment,
            });
    platform.chain(pairs).chain(orgs).collect()
}

async fn load<R: BillingRepo>(repo: &R, cfg: &BacklogConfig) -> Result<Blocked, BillingError> {
    let backlog = repo
        .backlog(
            cfg.org_deployment_threshold,
            cfg.platform_deployment_threshold,
        )
        .await?;
    let paused = repo.contract_pauses().await?;
    Ok(Blocked { backlog, paused })
}
