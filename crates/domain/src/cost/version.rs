//! The price version an operation is billed under (spec §8.8).

use serde::{Deserialize, Serialize};

use crate::ids::CatalogVersionId;

/// Revision of the immutable price-override version rows (`price_override_versions`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct OverridesRevision(pub u64);

/// `price_version = (catalog_version_id, overrides_revision)`: fixed at admission, used by
/// settlement and reconciliation so a cost can be recomputed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PriceVersion {
    pub catalog: CatalogVersionId,
    pub overrides: OverridesRevision,
}
