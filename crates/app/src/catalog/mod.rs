//! Price catalog use cases (design §8.8).

mod refresh;

use std::sync::Arc;

use litellm_domain::cost::catalog::{CatalogDocument, CatalogEntry};
use litellm_domain::cost::version::PriceVersion;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{PriceLookup, ProviderId, upstream_model_of};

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

/// Whether the catalog prices `captured` as served by `deployment`, the one test behind
/// `catalog_only` (§8.4.2.2): the request path refuses a model it fails and `/v1/models` lists
/// only models it holds.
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
