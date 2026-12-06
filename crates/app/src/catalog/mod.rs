//! Price catalog use cases (design §8.8).

mod refresh;

use std::sync::Arc;

use litellm_domain::catalog::beta_headers::{self, Placed, Placement};
use litellm_domain::cost::catalog::{CatalogDocument, CatalogEntry};
use litellm_domain::cost::version::PriceVersion;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{BetaPlacements, PriceLookup, ProviderId, upstream_model_of};

use crate::config::SnapshotHandle;

pub use refresh::CatalogRefreshJob;

/// The catalog row of `model` served by `provider`: the model's own name, else the name the
/// catalog gives it under its provider (`mistral/mistral-small-latest`).
pub fn lookup<'a>(
    catalog: &'a CatalogDocument,
    provider: &str,
    model: &str,
) -> Option<&'a CatalogEntry> {
    catalog
        .entry(model)
        .or_else(|| catalog.entry(&format!("{provider}/{model}")))
}

/// The catalog rows of the snapshot's active catalog version, for the adapters' cost bounds. A
/// version other than the active one is not held, so its models are unpriced (fail closed).
#[derive(Clone)]
pub struct SnapshotPrices {
    snapshot: SnapshotHandle,
}

impl SnapshotPrices {
    pub fn new(snapshot: SnapshotHandle) -> SnapshotPrices {
        SnapshotPrices { snapshot }
    }
}

impl PriceLookup for SnapshotPrices {
    fn model(
        &self,
        version: &PriceVersion,
        provider: &ProviderId,
        model: &str,
    ) -> Option<Arc<CatalogEntry>> {
        let snapshot = self.snapshot.load();
        let active = snapshot.global.active_catalog.as_ref()?;
        if active.id != version.catalog {
            return None;
        }
        snapshot
            .entry_for(None, provider.0.as_str(), model, None)
            .map(Arc::new)
    }

    fn model_at(
        &self,
        version: &PriceVersion,
        provider: &ProviderId,
        model: &str,
        at: jiff::Timestamp,
    ) -> Option<Arc<CatalogEntry>> {
        let snapshot = self.snapshot.load();
        let active = snapshot.global.active_catalog.as_ref()?;
        if active.id != version.catalog {
            return None;
        }
        let markup = snapshot.adjustment_for(provider.0.as_str(), None, at);
        snapshot
            .entry_for(None, provider.0.as_str(), model, markup)
            .map(Arc::new)
    }

    fn model_for(
        &self,
        version: &PriceVersion,
        row: &DeploymentRow,
        provider: &ProviderId,
        model: &str,
        at: jiff::Timestamp,
    ) -> Option<Arc<CatalogEntry>> {
        let snapshot = self.snapshot.load();
        let active = snapshot.global.active_catalog.as_ref()?;
        if active.id != version.catalog {
            return None;
        }
        let markup = snapshot.adjustment_for(&row.provider, Some(row.model_group_id), at);
        snapshot
            .entry_for(row.owner_org, provider.0.as_str(), model, markup)
            .map(Arc::new)
    }
}

/// The active beta header catalog of the snapshot, read at call time so a new version applies
/// without a restart. No catalog loaded: every beta is stripped (fail closed).
#[derive(Clone)]
pub struct SnapshotBetaPlacements {
    snapshot: SnapshotHandle,
}

impl SnapshotBetaPlacements {
    pub fn new(snapshot: SnapshotHandle) -> SnapshotBetaPlacements {
        SnapshotBetaPlacements { snapshot }
    }
}

impl std::fmt::Debug for SnapshotBetaPlacements {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SnapshotBetaPlacements")
            .finish_non_exhaustive()
    }
}

impl BetaPlacements for SnapshotBetaPlacements {
    fn placement(&self, provider: &str, beta: &str) -> Placement {
        match &self.snapshot.load().beta_headers {
            Some(catalog) => beta_headers::resolve(catalog, provider, beta),
            None => Placement::Strip,
        }
    }

    fn placed(&self, provider: &str, beta: &str) -> Placed {
        match &self.snapshot.load().beta_headers {
            Some(catalog) => beta_headers::place(catalog, provider, beta),
            None => Placed::default(),
        }
    }
}

/// Whether the catalog prices `captured` as served by `deployment`, the one test a wildcard group
/// serves a model by (§8.4.2.2, user ruling 2026-12-06): the request path refuses a model it fails
/// and `/v1/models` lists only models it holds.
pub fn prices_capture(
    catalog: Option<&CatalogDocument>,
    deployment: &DeploymentRow,
    captured: &str,
) -> bool {
    catalog.is_some_and(|catalog| {
        lookup(
            catalog,
            &deployment.provider,
            &upstream_model_of(deployment, Some(captured)),
        )
        .is_some()
    })
}
