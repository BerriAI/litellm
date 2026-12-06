//! Keeps the published [`Snapshot`] equal to the database (design §8.12, plan D14).
//!
//! Startup is three explicit steps: subscribe (LISTEN is active when it returns), load the full
//! snapshot, drain the backlog. Subscribing before reading guarantees that a change committed
//! while the snapshot is being read is either contained in it or delivered as a notification.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use litellm_domain::catalog::beta_headers::{self, Catalog as BetaCatalog, MAX_BETA_CATALOG_BYTES};
use litellm_domain::ids::OrgId;
use litellm_ports::catalog::{CatalogStore, CatalogStoreError};
use litellm_ports::clock::Clock;
use litellm_ports::config::{
    ConfigNotification, ConfigScope, ConfigSubscription, GlobalConfig, RevisionVector,
    SnapshotError, SnapshotSource, SubscriptionEvent,
};
use litellm_ports::telemetry::{NoopPlatformMetrics, PlatformMetrics};
use tokio::sync::broadcast;
use tokio_util::sync::CancellationToken;

use crate::end_users::EndUserInvalidation;

use super::snapshot::{
    Invalidation, InvalidationScope, Shared, Snapshot, SnapshotHandle, StaleReason, SyncState,
};

const EVENT_CAPACITY: usize = 64;
/// End-user invalidations a follower may fall behind by before it must clear its cache.
const END_USER_CAPACITY: usize = 1024;
const RETRY_INITIAL: Duration = Duration::from_secs(1);
const RETRY_MAX: Duration = Duration::from_secs(30);

/// Timing of reconciliation and of the freshness contract.
#[derive(Debug, Clone, Copy)]
pub struct ReloadConfig {
    /// Period of the revision-vector check that backstops lost notifications.
    pub check_interval: Duration,
    /// How long a confirmation keeps the snapshot admissible.
    pub deadline: Duration,
}

impl Default for ReloadConfig {
    fn default() -> ReloadConfig {
        ReloadConfig {
            check_interval: Duration::from_secs(60),
            deadline: Duration::from_secs(120),
        }
    }
}

/// Failure of a reload step; the published snapshot is unchanged.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ReloadError {
    #[error("the configuration subscription has not been established")]
    NotSubscribed,
    #[error(transparent)]
    Snapshot(#[from] SnapshotError),
    #[error(transparent)]
    Catalog(#[from] CatalogStoreError),
}

/// What handling an event did to the snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReloadOutcome {
    Ignored,
    Partial(BTreeSet<OrgId>),
    Full,
}

/// Reloader progress, emitted after the state it reports has been published.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReloaderEvent {
    Subscribed,
    Lost,
    FullLoaded(RevisionVector),
    PartialLoaded(BTreeSet<OrgId>),
    ReloadFailed(String),
}

/// Owns the subscription and publishes snapshots through the paired [`SnapshotHandle`].
pub struct Reloader<S: SnapshotSource, K: CatalogStore, C: Clock> {
    source: S,
    catalog: K,
    clock: C,
    cfg: ReloadConfig,
    subscription: Option<S::Subscription>,
    shared: Arc<Shared>,
    events: broadcast::Sender<ReloaderEvent>,
    /// End-user changes go to the EndUser cache, never to the snapshot (D16, R5).
    end_users: broadcast::Sender<EndUserInvalidation>,
    metrics: Arc<dyn PlatformMetrics>,
    /// Whether a subscription was established before, so that the next one is a reconnect.
    subscribed_before: bool,
}

impl<S: SnapshotSource, K: CatalogStore, C: Clock> Reloader<S, K, C> {
    pub fn new(source: S, catalog: K, clock: C, cfg: ReloadConfig) -> (Self, SnapshotHandle) {
        let shared = Arc::new(Shared::new());
        let (events, _) = broadcast::channel(EVENT_CAPACITY);
        let (end_users, _) = broadcast::channel(END_USER_CAPACITY);
        let handle = SnapshotHandle::new(Arc::clone(&shared));
        let reloader = Reloader {
            source,
            catalog,
            clock,
            cfg,
            subscription: None,
            shared,
            events,
            end_users,
            metrics: Arc::new(NoopPlatformMetrics),
            subscribed_before: false,
        };
        (reloader, handle)
    }

    /// Counts every subscription established after the first as a LISTEN reconnect.
    pub fn with_metrics(mut self, metrics: Arc<dyn PlatformMetrics>) -> Self {
        self.metrics = metrics;
        self
    }

    /// Best-effort event feed for observers: a receiver that falls more than `EVENT_CAPACITY`
    /// events behind gets `RecvError::Lagged` and skips the oldest ones. The applied snapshot and
    /// `sync_state` stay authoritative.
    pub fn events(&self) -> broadcast::Receiver<ReloaderEvent> {
        self.events.subscribe()
    }

    /// The EndUser cache's change feed (`EndUserCache::follow`): one `Evict` per end-user
    /// notification, and `Clear` when the subscription is lost and again whenever one is
    /// (re-)established, since end-user changes committed while no LISTEN was active were never
    /// announced.
    pub fn end_user_invalidations(&self) -> broadcast::Receiver<EndUserInvalidation> {
        self.end_users.subscribe()
    }

    /// Startup step 1: LISTEN is in effect when this returns.
    pub async fn subscribe(&mut self) -> Result<(), ReloadError> {
        let r = self.subscribe_inner().await;
        self.track(r)
    }

    /// Startup step 2: publishes the first full snapshot; requires [`Self::subscribe`].
    pub async fn load_initial(&mut self) -> Result<(), ReloadError> {
        if self.subscription.is_none() {
            return Err(ReloadError::NotSubscribed);
        }
        let r = self.full_reload().await;
        self.track(r).map(|_| ())
    }

    /// Startup step 3: reloads when the database moved on since [`Self::load_initial`].
    pub async fn drain_backlog(&mut self) -> Result<ReloadOutcome, ReloadError> {
        if self.subscription.is_none() {
            return Err(ReloadError::NotSubscribed);
        }
        let r = self.reload_if_behind().await;
        self.track(r)
    }

    /// The three startup steps in order.
    pub async fn start(&mut self) -> Result<(), ReloadError> {
        self.subscribe().await?;
        self.load_initial().await?;
        self.drain_backlog().await.map(|_| ())
    }

    pub async fn handle(&mut self, ev: SubscriptionEvent) -> Result<ReloadOutcome, ReloadError> {
        let r = match ev {
            SubscriptionEvent::Notification(n) => self.on_notification(n).await,
            SubscriptionEvent::EndUser(n) => {
                self.send_end_user(EndUserInvalidation::Evict(n));
                Ok(ReloadOutcome::Ignored)
            }
            SubscriptionEvent::Lost => self.on_lost().await,
        };
        self.track(r)
    }

    /// Compares the revision vector with the applied one; a difference means a lost notification.
    pub async fn periodic_check(&mut self) -> Result<ReloadOutcome, ReloadError> {
        if self.subscription.is_none() {
            return Err(ReloadError::NotSubscribed);
        }
        let r = self.reload_if_behind().await;
        self.track(r)
    }

    /// Applies events until `shutdown`, re-checking periodically and retrying failures with
    /// exponential backoff.
    pub async fn run(mut self, shutdown: CancellationToken) {
        let period = self.cfg.check_interval;
        let mut tick = tokio::time::interval_at(tokio::time::Instant::now() + period, period);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let mut retry: Option<Duration> = None;
        loop {
            if let Some(delay) = retry {
                tokio::select! {
                    biased;
                    () = shutdown.cancelled() => return,
                    () = tokio::time::sleep(delay) => {}
                }
                retry = match self.recover().await {
                    Ok(()) => None,
                    Err(_) => Some(delay.saturating_mul(2).min(RETRY_MAX)),
                };
                continue;
            }
            let Some(subscription) = self.subscription.as_mut() else {
                retry = Some(RETRY_INITIAL);
                continue;
            };
            let failed = tokio::select! {
                biased;
                () = shutdown.cancelled() => return,
                ev = subscription.next() => self.handle(ev).await.is_err(),
                _ = tick.tick() => self.periodic_check().await.is_err(),
            };
            if failed {
                retry = Some(RETRY_INITIAL);
            }
        }
    }

    /// Re-subscribes if the subscription is gone, then reloads everything.
    async fn recover(&mut self) -> Result<(), ReloadError> {
        let r = self.recover_inner().await;
        self.track(r)
    }

    async fn recover_inner(&mut self) -> Result<(), ReloadError> {
        if self.subscription.is_none() {
            self.subscribe_inner().await?;
        }
        self.full_reload().await.map(|_| ())
    }

    async fn subscribe_inner(&mut self) -> Result<(), ReloadError> {
        let subscription = self.source.subscribe().await?;
        self.subscription = Some(subscription);
        if self.subscribed_before {
            self.metrics.config_listen_reconnect();
        }
        self.subscribed_before = true;
        tracing::info!("configuration subscription established");
        self.send_end_user(EndUserInvalidation::Clear);
        self.emit(ReloaderEvent::Subscribed);
        Ok(())
    }

    async fn on_lost(&mut self) -> Result<ReloadOutcome, ReloadError> {
        let now = self.clock.now();
        self.shared.sync.store(Arc::new(SyncState::Stale {
            reason: StaleReason::ListenLost,
            since: now,
        }));
        let generation = self.shared.snapshot.load().generation;
        self.invalidate(generation, InvalidationScope::All);
        self.send_end_user(EndUserInvalidation::Clear);
        self.subscription = None;
        tracing::warn!("configuration subscription lost; reloading after re-subscribing");
        self.emit(ReloaderEvent::Lost);
        self.subscribe_inner().await?;
        self.full_reload().await
    }

    async fn on_notification(
        &mut self,
        n: ConfigNotification,
    ) -> Result<ReloadOutcome, ReloadError> {
        let applied = self.shared.snapshot.load_full();
        match (n.scope, applied.revisions.get(&n.scope)) {
            (_, Some(current)) if n.revision <= current => Ok(ReloadOutcome::Ignored),
            (ConfigScope::Org(org), Some(current)) if n.revision == current.saturating_add(1) => {
                self.reload_org(&applied, org, n.revision).await
            }
            _ => self.full_reload().await,
        }
    }

    async fn reload_if_behind(&mut self) -> Result<ReloadOutcome, ReloadError> {
        let current = self.source.read_revisions().await?;
        if current == self.shared.snapshot.load().revisions {
            self.mark_synced();
            Ok(ReloadOutcome::Ignored)
        } else {
            self.full_reload().await
        }
    }

    /// Publishes the one organization when it is the only thing that changed; any other
    /// difference between the database and the applied vector falls back to a full reload.
    async fn reload_org(
        &self,
        applied: &Arc<Snapshot>,
        org: OrgId,
        revision: u64,
    ) -> Result<ReloadOutcome, ReloadError> {
        let started = Instant::now();
        let mut part = self
            .source
            .load_scopes(&BTreeSet::from([ConfigScope::Org(org)]))
            .await?;
        let mut expected = applied.revisions.clone();
        let mut actual = part.revisions.clone();
        expected.orgs.remove(&org);
        actual.orgs.remove(&org);
        let only_this_org = part.revisions.orgs.get(&org) == Some(&revision) && expected == actual;
        let loaded = part.orgs.remove(&org);
        let Some(entry) = loaded.filter(|_| only_this_org) else {
            return self.full_reload().await;
        };
        let mut orgs = applied.orgs.clone();
        match entry {
            Some(config) => {
                orgs.insert(org, Arc::new(config));
            }
            None => {
                orgs.remove(&org);
            }
        }
        let generation = applied.generation.saturating_add(1);
        self.shared.snapshot.store(Arc::new(Snapshot {
            revisions: part.revisions,
            global: Arc::clone(&applied.global),
            orgs,
            catalog: applied.catalog.clone(),
            beta_headers: applied.beta_headers.clone(),
            org_catalogs: applied.org_catalogs.clone(),
            cost_adjustments: Arc::clone(&applied.cost_adjustments),
            generation,
        }));
        self.mark_synced();
        let scope = BTreeSet::from([org]);
        self.invalidate(generation, InvalidationScope::Orgs(scope.clone()));
        tracing::info!(
            org = %org,
            revision,
            generation,
            elapsed_ms = elapsed_ms(started),
            "organization configuration reloaded"
        );
        self.emit(ReloaderEvent::PartialLoaded(scope.clone()));
        Ok(ReloadOutcome::Partial(scope))
    }

    async fn full_reload(&self) -> Result<ReloadOutcome, ReloadError> {
        let started = Instant::now();
        let data = self.source.load_full().await?;
        let prev = self.shared.snapshot.load_full();
        let catalog = self.resolve_catalog(&prev, &data.global).await?;
        let beta_headers = self.resolve_beta_headers(&prev, &data.global).await;
        let (org_catalogs, cost_adjustments) = price_overlays(&prev, &catalog, &data.global);
        let global = if *prev.global == data.global {
            Arc::clone(&prev.global)
        } else {
            Arc::new(data.global)
        };
        let orgs: imbl::HashMap<OrgId, Arc<_>> = data
            .orgs
            .into_iter()
            .map(|(id, config)| match prev.orgs.get(&id) {
                Some(old) if **old == config => (id, Arc::clone(old)),
                _ => (id, Arc::new(config)),
            })
            .collect();
        let generation = prev.generation.saturating_add(1);
        self.shared.snapshot.store(Arc::new(Snapshot {
            revisions: data.revisions.clone(),
            global,
            orgs,
            catalog,
            beta_headers,
            org_catalogs,
            cost_adjustments,
            generation,
        }));
        self.mark_synced();
        self.invalidate(generation, InvalidationScope::All);
        tracing::info!(
            global_revision = data.revisions.global,
            orgs = data.revisions.orgs.len(),
            generation,
            elapsed_ms = elapsed_ms(started),
            "configuration fully reloaded"
        );
        self.emit(ReloaderEvent::FullLoaded(data.revisions));
        Ok(ReloadOutcome::Full)
    }

    /// Reuses the previous catalog document when the active version did not change.
    async fn resolve_catalog(
        &self,
        prev: &Snapshot,
        global: &GlobalConfig,
    ) -> Result<Option<Arc<litellm_domain::cost::catalog::CatalogDocument>>, ReloadError> {
        let Some(meta) = &global.active_catalog else {
            return Ok(None);
        };
        if let (Some(old), Some(doc)) = (&prev.global.active_catalog, &prev.catalog)
            && old.id == meta.id
            && prev.global.overrides_revision == global.overrides_revision
        {
            return Ok(Some(Arc::clone(doc)));
        }
        let document = self.catalog.load_document(meta.id).await?;
        Ok(Some(overlaid(
            document,
            global.overrides_revision,
            &global.price_overrides,
        )))
    }

    /// Reuses the previous beta header catalog when the active version did not change. A version
    /// that cannot be read or does not parse keeps the catalog held before (last good) and is
    /// logged; the first load of such a version leaves none, which strips every beta.
    async fn resolve_beta_headers(
        &self,
        prev: &Snapshot,
        global: &GlobalConfig,
    ) -> Option<Arc<BetaCatalog>> {
        let meta = global.active_beta_headers.as_ref()?;
        if let Some(old) = &prev.global.active_beta_headers
            && old.id == meta.id
        {
            return prev.beta_headers.clone();
        }
        let loaded = self
            .catalog
            .load_raw(meta.id, MAX_BETA_CATALOG_BYTES)
            .await
            .map_err(|error| error.to_string())
            .and_then(|raw| beta_headers::parse(&raw).map_err(|issue| issue.to_string()));
        match loaded {
            Ok(catalog) => Some(Arc::new(catalog)),
            Err(reason) => {
                tracing::error!(
                    event = "beta_headers_catalog_unusable",
                    version = %meta.id,
                    %reason,
                    "keeping the last good beta header catalog"
                );
                prev.beta_headers.clone()
            }
        }
    }

    fn mark_synced(&self) {
        self.shared.sync.store(Arc::new(SyncState::Synced {
            confirmed_at: self.clock.now(),
        }));
    }

    fn invalidate(&self, generation: u64, scope: InvalidationScope) {
        self.shared
            .invalidations
            .send_modify(|current| *current = Invalidation { generation, scope });
    }

    fn send_end_user(&self, inv: EndUserInvalidation) {
        if self.end_users.send(inv).is_err() {
            tracing::trace!("no end-user cache follows the reloader");
        }
    }

    fn emit(&self, ev: ReloaderEvent) {
        if self.events.send(ev).is_err() {
            tracing::trace!("no reloader event subscribers");
        }
    }

    /// Records a failed load as `Stale(ReloadFailed)` without touching the snapshot.
    fn track<T>(&self, result: Result<T, ReloadError>) -> Result<T, ReloadError> {
        if let Err(e) = &result
            && *e != ReloadError::NotSubscribed
        {
            let message = e.to_string();
            let since = match &**self.shared.sync.load() {
                SyncState::Stale { since, .. } => *since,
                SyncState::Starting | SyncState::Synced { .. } => self.clock.now(),
            };
            self.shared.sync.store(Arc::new(SyncState::Stale {
                reason: StaleReason::ReloadFailed(message.clone()),
                since,
            }));
            tracing::warn!(error = %message, "configuration reload failed; keeping the applied snapshot");
            self.emit(ReloaderEvent::ReloadFailed(message));
        }
        result
    }
}

fn elapsed_ms(started: Instant) -> u128 {
    started.elapsed().as_millis()
}

/// The prices of one price version (§8.8): the catalog with its overrides laid over it, the
/// organization catalogs and the cost adjustments.
#[derive(Debug, Clone)]
pub(crate) struct VersionedPrices {
    pub(crate) catalog: Arc<litellm_domain::cost::catalog::CatalogDocument>,
    pub(crate) org_catalogs: OrgCatalogs,
    pub(crate) cost_adjustments: Arc<litellm_domain::cost::backfill::CostAdjustments>,
}

/// Builds the prices of the version whose catalog is `document` and whose override revision
/// `revision` holds `content`, the way the reloader builds them for the snapshot.
pub(crate) fn versioned_prices(
    document: Arc<litellm_domain::cost::catalog::CatalogDocument>,
    revision: u64,
    content: &Option<serde_json::Value>,
) -> VersionedPrices {
    let catalog = overlaid(document, revision, content);
    let (org_catalogs, cost_adjustments) =
        org_overlays(&Some(Arc::clone(&catalog)), revision, content);
    VersionedPrices {
        catalog,
        org_catalogs,
        cost_adjustments,
    }
}

/// The catalog with the price overrides of the snapshot's revision laid over it (§8.8), so that
/// admission and settlement price under the same overrides as the backfill, with no read per
/// request. An override document that cannot be read leaves the catalog as it is, which
/// under-prices nothing: a price only an override gives is then missing, as before.
fn overlaid(
    document: Arc<litellm_domain::cost::catalog::CatalogDocument>,
    revision: u64,
    content: &Option<serde_json::Value>,
) -> Arc<litellm_domain::cost::catalog::CatalogDocument> {
    let Some(content) = content else {
        return document;
    };
    let parsed = match litellm_domain::cost::backfill::parse_model_prices(content) {
        Ok(parsed) => parsed,
        Err(error) => {
            tracing::error!(
                revision = revision,
                %error,
                "price_override_document_unreadable"
            );
            return document;
        }
    };
    for (model, error) in &parsed.rejected {
        tracing::error!(
            revision = revision,
            model,
            %error,
            "price_override_rejected"
        );
    }
    Arc::new(document.with_price_overrides(&parsed.prices))
}

type OrgCatalogs = imbl::HashMap<OrgId, Arc<litellm_domain::cost::catalog::CatalogDocument>>;

/// The organization catalogs and the cost adjustments of the price version `global` holds (§8.8),
/// reused from `prev` while the catalog and the overrides revision are those it was built from.
/// A document that cannot be read yields none, which prices an organization's private
/// deployment from the active catalog and adjusts nothing; the error is logged each time the
/// version is loaded.
fn price_overlays(
    prev: &Snapshot,
    catalog: &Option<Arc<litellm_domain::cost::catalog::CatalogDocument>>,
    global: &GlobalConfig,
) -> (
    OrgCatalogs,
    Arc<litellm_domain::cost::backfill::CostAdjustments>,
) {
    let unchanged = match (&prev.catalog, catalog) {
        (Some(old), Some(new)) => Arc::ptr_eq(old, new),
        (None, None) => true,
        _ => false,
    };
    if unchanged && prev.global.overrides_revision == global.overrides_revision {
        return (
            prev.org_catalogs.clone(),
            Arc::clone(&prev.cost_adjustments),
        );
    }
    org_overlays(catalog, global.overrides_revision, &global.price_overrides)
}

/// The organization catalogs and the cost adjustments of override revision `revision` with
/// content `content`, laid over `catalog`.
fn org_overlays(
    catalog: &Option<Arc<litellm_domain::cost::catalog::CatalogDocument>>,
    revision: u64,
    content: &Option<serde_json::Value>,
) -> (
    OrgCatalogs,
    Arc<litellm_domain::cost::backfill::CostAdjustments>,
) {
    let Some(content) = content else {
        return Default::default();
    };
    let adjustments = match litellm_domain::cost::backfill::CostAdjustments::parse(content) {
        Ok(adjustments) => {
            for (id, reason) in &adjustments.rejected {
                tracing::error!(
                    revision = revision,
                    adjustment = id,
                    reason,
                    "cost_adjustment_rejected"
                );
            }
            adjustments
        }
        Err(error) => {
            tracing::error!(
                revision = revision,
                %error,
                "cost_adjustments_unreadable"
            );
            Default::default()
        }
    };
    let org_catalogs = match (
        catalog,
        litellm_domain::cost::backfill::parse_org_prices(content),
    ) {
        (Some(document), Ok(orgs)) => orgs
            .into_iter()
            .map(|(org, parsed)| {
                for (model, error) in &parsed.rejected {
                    tracing::error!(
                        revision = revision,
                        org = %org,
                        model,
                        %error,
                        "org_price_override_rejected"
                    );
                }
                (org, Arc::new(document.with_price_overrides(&parsed.prices)))
            })
            .collect(),
        (_, Err(error)) => {
            tracing::error!(
                revision = revision,
                %error,
                "org_price_overrides_unreadable"
            );
            OrgCatalogs::new()
        }
        (None, Ok(_)) => OrgCatalogs::new(),
    };
    (org_catalogs, Arc::new(adjustments))
}
