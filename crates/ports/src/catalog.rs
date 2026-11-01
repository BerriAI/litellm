//! Price catalog versions and their store (design §8.8).

use std::future::Future;
use std::sync::Arc;

use litellm_domain::cost::catalog::CatalogDocument;
use litellm_domain::ids::CatalogVersionId;

/// Kind of document a catalog version holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocKind {
    PriceCatalog,
    BetaHeaders,
}

/// Where a catalog version came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CatalogOrigin {
    Embedded,
    Remote { url: String },
}

/// Metadata of a stored catalog version.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogVersionMeta {
    pub id: CatalogVersionId,
    pub doc_kind: DocKind,
    pub content_sha256: String,
    pub entry_count: u32,
    pub source: CatalogOrigin,
}

/// Failure to read a catalog version.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CatalogStoreError {
    #[error("database error: {0}")]
    Db(String),
    /// The stored bytes do not decompress, parse, or match their recorded digest.
    #[error("stored catalog is corrupt: {0}")]
    Corrupt(String),
    #[error("catalog version {0} not found")]
    NotFound(CatalogVersionId),
}

/// Read access to stored catalog versions.
pub trait CatalogStore: Send + Sync {
    /// Loads and verifies one stored catalog document.
    fn load_document(
        &self,
        id: CatalogVersionId,
    ) -> impl Future<Output = Result<Arc<CatalogDocument>, CatalogStoreError>> + Send;
}
