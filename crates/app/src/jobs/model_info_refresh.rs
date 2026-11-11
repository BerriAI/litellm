//! Upstream model info refresh (design §8.16, plan P5 Task 11, D35): a local loop on every
//! instance (not leader-elected) that lists the models of each deployment whose provider
//! declares `remote_model_info` and keeps the result in an in-memory cache. Nothing is written to
//! the database. A deployment that cannot be listed keeps its previous entry, one that is no
//! longer an enabled deployment of an available group loses it.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use arc_swap::ArcSwap;
use litellm_domain::ids::DeploymentId;
use litellm_ports::provider::{ProviderId, ProviderRegistry};
use litellm_ports::telemetry::{LoopMetrics, LoopName};
use tokio::time::MissedTickBehavior;
use tokio_util::sync::CancellationToken;

use super::discovery::list_deployment;
use super::targets;
use crate::config::SnapshotHandle;
use crate::inference::CredentialResolver;

/// How often the models of the upstreams are refreshed (§8.16).
pub const MODEL_INFO_PERIOD: Duration = Duration::from_secs(300);

const MIN_INTERVAL: Duration = Duration::from_millis(1);

/// The sanitized model ids last listed per deployment.
#[derive(Debug, Default)]
pub struct ModelInfoCache {
    entries: ArcSwap<BTreeMap<DeploymentId, Arc<[String]>>>,
}

impl ModelInfoCache {
    pub fn models(&self, deployment: DeploymentId) -> Option<Arc<[String]>> {
        self.entries.load().get(&deployment).cloned()
    }

    pub fn len(&self) -> usize {
        self.entries.load().len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.load().is_empty()
    }
}

/// What one pass did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefreshReport {
    pub refreshed: usize,
    pub failed: usize,
}

/// Refreshes the model lists of the deployments that declare `remote_model_info`.
pub struct ModelInfoRefresh {
    pub snapshot: SnapshotHandle,
    pub providers: Arc<ProviderRegistry>,
    pub credentials: Arc<dyn CredentialResolver>,
    pub cache: Arc<ModelInfoCache>,
    pub metrics: Arc<dyn LoopMetrics>,
}

impl ModelInfoRefresh {
    pub async fn refresh_once(&self) -> RefreshReport {
        let snapshot = self.snapshot.load();
        let previous = self.cache.entries.load_full();
        let mut next = BTreeMap::new();
        let mut report = RefreshReport {
            refreshed: 0,
            failed: 0,
        };
        for target in targets(&snapshot) {
            let lister = self
                .providers
                .get(&ProviderId(target.deployment.provider.clone()))
                .and_then(|ports| ports.models.clone())
                .filter(|lister| lister.refreshes_model_info());
            let Some(lister) = lister else { continue };
            let id = target.deployment.id;
            match list_deployment(self.credentials.as_ref(), lister.as_ref(), &target).await {
                Ok(models) => {
                    report.refreshed += 1;
                    next.insert(id, Arc::from(models.ids));
                }
                Err(reason) => {
                    report.failed += 1;
                    tracing::warn!(
                        event = "model_info_refresh_failed",
                        provider = %target.deployment.provider,
                        deployment = %id,
                        %reason
                    );
                    if let Some(kept) = previous.get(&id) {
                        next.insert(id, Arc::clone(kept));
                    }
                }
            }
        }
        self.cache.entries.store(Arc::new(next));
        if report.failed == 0 {
            self.metrics
                .success(LoopName::ModelInfoRefresh, jiff::Timestamp::now());
        } else {
            self.metrics.failure(LoopName::ModelInfoRefresh);
        }
        report
    }

    /// Refreshes at once and then every `period` until `shutdown`.
    pub async fn run(self, period: Duration, shutdown: CancellationToken) {
        let mut ticker = tokio::time::interval(period.max(MIN_INTERVAL));
        ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                () = shutdown.cancelled() => return,
                _ = ticker.tick() => {}
            }
            let report = self.refresh_once().await;
            tracing::debug!(
                event = "model_info_refreshed",
                refreshed = report.refreshed,
                failed = report.failed
            );
        }
    }
}
