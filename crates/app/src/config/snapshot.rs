//! The published configuration snapshot and the read side shared with request paths.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use arc_swap::ArcSwap;
use litellm_domain::catalog::beta_headers::Catalog as BetaCatalog;
use litellm_domain::cost::backfill::CostAdjustments;
use litellm_domain::cost::catalog::{CatalogDocument, CatalogEntry};
use litellm_domain::cost::price::Markup;
use litellm_domain::ids::{DeploymentId, ModelGroupId, OrgId};
use litellm_ports::config::{DeploymentRow, GlobalConfig, McpConfig, OrgConfig, RevisionVector};
use tokio::sync::watch;

/// Immutable view of all configuration; replaced atomically, never mutated.
#[derive(Debug, Clone)]
pub struct Snapshot {
    pub revisions: RevisionVector,
    pub global: Arc<GlobalConfig>,
    pub orgs: imbl::HashMap<OrgId, Arc<OrgConfig>>,
    /// The active price catalog, loaded together with the snapshot that names it.
    pub catalog: Option<Arc<CatalogDocument>>,
    /// The active Anthropic beta header catalog, loaded with the snapshot that names it. `None`
    /// when no version is active or the active one does not load and none was held before.
    pub beta_headers: Option<Arc<BetaCatalog>>,
    /// The catalog with the entries an organization holds laid over it, for each organization that
    /// holds any. Only that organization's private deployments are priced from it (§8.8).
    pub org_catalogs: imbl::HashMap<OrgId, Arc<CatalogDocument>>,
    /// The live cost adjustments of the price version the snapshot holds.
    pub cost_adjustments: Arc<CostAdjustments>,
    pub generation: u64,
}

impl Snapshot {
    /// This snapshot with the prices of another price version (§8.8): everything that is not a price
    /// (deployments, groups, grants) stays current.
    pub(crate) fn with_prices(&self, prices: &super::VersionedPrices) -> Snapshot {
        Snapshot {
            catalog: Some(Arc::clone(&prices.catalog)),
            org_catalogs: prices.org_catalogs.clone(),
            cost_adjustments: Arc::clone(&prices.cost_adjustments),
            ..self.clone()
        }
    }

    /// The catalog that prices a deployment of `owner`: the organization's own when it holds price
    /// overrides, the active catalog otherwise. A gateway-wide deployment never sees an
    /// organization's entries.
    pub fn catalog_for(&self, owner: Option<OrgId>) -> Option<&CatalogDocument> {
        owner
            .and_then(|org| self.org_catalogs.get(&org))
            .map(|document| &**document)
            .or(self.catalog.as_deref())
    }

    /// The cost adjustment of the price version that applies at `at` to a call served by
    /// `provider`; a call of a model group names it, one without a group (a resource, a guardrail,
    /// a passthrough) is adjusted at the provider's level only.
    pub fn adjustment_for(
        &self,
        provider: &str,
        group: Option<ModelGroupId>,
        at: jiff::Timestamp,
    ) -> Option<Markup> {
        self.cost_adjustments.resolve(provider, group, at)
    }

    /// The catalog entry that prices `model` served by `provider` for `owner`: the owner
    /// organization's own catalog for its private deployments, the cost adjustment `markup` laid
    /// over the rates. The one function every billing path prices from, so the admission bound, the
    /// settlement and the estimate agree.
    pub fn entry_for(
        &self,
        owner: Option<OrgId>,
        provider: &str,
        model: &str,
        markup: Option<Markup>,
    ) -> Option<CatalogEntry> {
        let entry = crate::catalog::lookup(self.catalog_for(owner)?, provider, model)?;
        Some(match markup {
            Some(markup) => entry.clone().with_markup(markup),
            None => entry.clone(),
        })
    }

    /// [`entry_for`](Snapshot::entry_for) for a call of the deployment `row`, adjusted as of `at`.
    pub fn priced_entry(
        &self,
        row: &DeploymentRow,
        model: &str,
        at: jiff::Timestamp,
    ) -> Option<CatalogEntry> {
        let markup = self.adjustment_for(&row.provider, Some(row.model_group_id), at);
        self.entry_for(row.owner_org, &row.provider, model, markup)
    }

    /// The deployment `id` among the global ones and those of `org`, with the name of its model
    /// group.
    pub fn deployment(&self, org: OrgId, id: DeploymentId) -> Option<(&DeploymentRow, &str)> {
        let own = self.orgs.get(&org).map(|config| {
            (
                config.deployments.as_slice(),
                config.model_groups.as_slice(),
            )
        });
        let global = (
            self.global.deployments.as_slice(),
            self.global.model_groups.as_slice(),
        );
        std::iter::once(global)
            .chain(own)
            .find_map(|(deployments, groups)| {
                let row = deployments.iter().find(|row| row.id == id)?;
                let group = groups.iter().find(|group| group.id == row.model_group_id)?;
                Some((row, group.name.as_str()))
            })
    }
}

/// Why the snapshot is no longer confirmed current.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StaleReason {
    ListenLost,
    ReloadFailed(String),
}

/// Whether the snapshot is confirmed against the database.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SyncState {
    Starting,
    Synced {
        confirmed_at: jiff::Timestamp,
    },
    Stale {
        reason: StaleReason,
        since: jiff::Timestamp,
    },
}

/// Which cached entries a change invalidates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvalidationScope {
    All,
    Orgs(BTreeSet<OrgId>),
}

/// A published invalidation, carrying the snapshot generation it belongs to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Invalidation {
    pub generation: u64,
    pub scope: InvalidationScope,
}

pub(super) struct Shared {
    pub(super) snapshot: ArcSwap<Snapshot>,
    pub(super) sync: ArcSwap<SyncState>,
    pub(super) invalidations: watch::Sender<Invalidation>,
}

impl Shared {
    pub(super) fn new() -> Shared {
        let empty = Snapshot {
            revisions: RevisionVector::default(),
            global: Arc::new(GlobalConfig {
                model_groups: Vec::new(),
                deployments: Vec::new(),
                credentials: Vec::new(),
                active_catalog: None,
                active_beta_headers: None,
                kek: None,
                overrides_revision: 0,
                price_overrides: None,
                mcp: McpConfig::default(),
                guardrails: Default::default(),
                policies: Default::default(),
                router_profiles: Vec::new(),
            }),
            orgs: imbl::HashMap::new(),
            catalog: None,
            beta_headers: None,
            org_catalogs: imbl::HashMap::new(),
            cost_adjustments: Arc::default(),
            generation: 0,
        };
        let (invalidations, _) = watch::channel(Invalidation {
            generation: 0,
            scope: InvalidationScope::All,
        });
        Shared {
            snapshot: ArcSwap::from_pointee(empty),
            sync: ArcSwap::from_pointee(SyncState::Starting),
            invalidations,
        }
    }
}

/// Cheap, cloneable read access to the current snapshot and its sync state.
#[derive(Clone)]
pub struct SnapshotHandle {
    shared: Arc<Shared>,
}

impl SnapshotHandle {
    pub(super) fn new(shared: Arc<Shared>) -> SnapshotHandle {
        SnapshotHandle { shared }
    }

    pub fn load(&self) -> Arc<Snapshot> {
        self.shared.snapshot.load_full()
    }

    pub fn sync_state(&self) -> SyncState {
        SyncState::clone(&self.shared.sync.load())
    }

    /// True when the snapshot was confirmed against the database no more than `deadline` ago.
    pub fn is_admissible(&self, now: jiff::Timestamp, deadline: Duration) -> bool {
        match &**self.shared.sync.load() {
            SyncState::Synced { confirmed_at } => {
                let limit =
                    jiff::SignedDuration::try_from(deadline).unwrap_or(jiff::SignedDuration::MAX);
                now.duration_since(*confirmed_at) <= limit
            }
            SyncState::Starting | SyncState::Stale { .. } => false,
        }
    }

    pub fn subscribe_invalidations(&self) -> watch::Receiver<Invalidation> {
        self.shared.invalidations.subscribe()
    }
}
