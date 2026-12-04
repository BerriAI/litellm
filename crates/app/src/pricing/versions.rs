//! The prices of a recorded price version (design §8.8): an operation has one price version,
//! fixed at admission, and every later phase of it is bounded under that version, never under the
//! current one. A version other than the snapshot's is read from the versioned store (the stored
//! catalog document and the stored override revision) and kept in a small bounded cache.

use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::cost::version::PriceVersion;
use litellm_ports::catalog::CatalogStore;
use litellm_ports::pricing_admin::PriceOverrideRepo;
use moka::future::Cache;

use crate::config::{Snapshot, VersionedPrices, versioned_prices};

/// How many versions the cache keeps: an operation is recorded under one version, and few
/// versions are in use at a time.
const CACHED_VERSIONS: u64 = 16;
/// How long a loaded version stays cached; a stored version is immutable, so this only bounds
/// the memory a version that is no longer used holds.
const CACHE_TTL: Duration = Duration::from_secs(600);

/// Why the prices of a version could not be had.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PriceBookError {
    /// The store does not hold the catalog document or the override revision of the version.
    #[error("price version {0:?} is not stored")]
    Missing(PriceVersion),
    /// The store could not be read.
    #[error("price version {version:?} could not be read: {reason}")]
    Unreadable {
        version: PriceVersion,
        reason: String,
    },
}

/// The snapshot as it priced under a recorded version.
pub trait PriceBook: Send + Sync {
    /// `current` with the prices of `version`: `current` itself when it holds that version, else
    /// the stored version. A version that cannot be had is an error; the current prices are never
    /// a fallback.
    fn at<'a>(
        &'a self,
        current: &'a Snapshot,
        version: PriceVersion,
    ) -> BoxFuture<'a, Result<Snapshot, PriceBookError>>;
}

/// [`PriceBook`] over the catalog store and the override versions.
pub struct StoredPriceBook<K, O> {
    catalog: K,
    overrides: O,
    cache: Cache<PriceVersion, Arc<VersionedPrices>>,
}

impl<K: CatalogStore, O: PriceOverrideRepo> StoredPriceBook<K, O> {
    pub fn new(catalog: K, overrides: O) -> StoredPriceBook<K, O> {
        StoredPriceBook {
            catalog,
            overrides,
            cache: Cache::builder()
                .max_capacity(CACHED_VERSIONS)
                .time_to_live(CACHE_TTL)
                .build(),
        }
    }

    async fn load(&self, version: PriceVersion) -> Result<Arc<VersionedPrices>, PriceBookError> {
        let unreadable = |reason: String| PriceBookError::Unreadable { version, reason };
        let document = match self.catalog.load_document(version.catalog).await {
            Ok(document) => document,
            Err(litellm_ports::catalog::CatalogStoreError::NotFound(_)) => {
                return Err(PriceBookError::Missing(version));
            }
            Err(error) => return Err(unreadable(error.to_string())),
        };
        let content = self
            .overrides
            .at_revision(version.overrides.0)
            .await
            .map_err(|error| unreadable(error.to_string()))?
            .ok_or(PriceBookError::Missing(version))?;
        Ok(Arc::new(versioned_prices(
            document,
            version.overrides.0,
            &Some(content),
        )))
    }
}

/// Whether `current` holds `version`.
fn holds(current: &Snapshot, version: PriceVersion) -> bool {
    current
        .global
        .active_catalog
        .as_ref()
        .is_some_and(|catalog| catalog.id == version.catalog)
        && current.global.overrides_revision == version.overrides.0
}

impl<K: CatalogStore, O: PriceOverrideRepo> PriceBook for StoredPriceBook<K, O> {
    fn at<'a>(
        &'a self,
        current: &'a Snapshot,
        version: PriceVersion,
    ) -> BoxFuture<'a, Result<Snapshot, PriceBookError>> {
        Box::pin(async move {
            if holds(current, version) {
                return Ok(current.clone());
            }
            let prices = self
                .cache
                .try_get_with(version, self.load(version))
                .await
                .map_err(|error| PriceBookError::clone(&error))?;
            Ok(current.with_prices(&prices))
        })
    }
}
