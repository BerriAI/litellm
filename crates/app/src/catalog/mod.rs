//! Price catalog use cases (design §8.8).

mod refresh;

use std::sync::Arc;

use litellm_domain::cost::catalog::CatalogEntry;
use litellm_domain::cost::version::PriceVersion;
use litellm_ports::provider::{PriceLookup, ProviderId};

use crate::config::SnapshotHandle;

pub use refresh::CatalogRefreshJob;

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
        _: &ProviderId,
        model: &str,
    ) -> Option<Arc<CatalogEntry>> {
        let snapshot = self.snapshot.load();
        let active = snapshot.global.active_catalog.as_ref()?;
        if active.id != version.catalog {
            return None;
        }
        snapshot
            .catalog
            .as_deref()?
            .entry(model)
            .cloned()
            .map(Arc::new)
    }
}
