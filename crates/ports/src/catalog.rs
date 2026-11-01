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

/// Result of storing a catalog version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UpsertOutcome {
    pub id: CatalogVersionId,
    /// Whether this call made the version the active one of its kind.
    pub activated: bool,
}

/// Failure to read a catalog version.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CatalogStoreError {
    #[error("database error: {0}")]
    Db(String),
    /// The stored bytes do not decompress, parse, or match their recorded digest.
    #[error("stored catalog is corrupt: {0}")]
    Corrupt(String),
    /// The raw bytes handed to a write do not hash to the parsed document's digest.
    #[error("raw catalog bytes do not match the parsed document digest")]
    Mismatch,
    /// The catalog could not be encoded for storage.
    #[error("cannot encode catalog for storage: {0}")]
    Encode(String),
    #[error("catalog version {0} not found")]
    NotFound(CatalogVersionId),
}

/// Stored catalog versions.
pub trait CatalogStore: Send + Sync {
    /// Loads and verifies one stored catalog document.
    fn load_document(
        &self,
        id: CatalogVersionId,
    ) -> impl Future<Output = Result<Arc<CatalogDocument>, CatalogStoreError>> + Send;

    /// Stores `raw` (already parsed into `doc`) as an embedded version, keyed by content digest,
    /// and activates it when `kind` has no active version. An existing active version is never
    /// replaced. `doc` must be the parse of `raw`.
    fn upsert_embedded(
        &self,
        kind: DocKind,
        raw: &[u8],
        doc: &CatalogDocument,
    ) -> impl Future<Output = Result<UpsertOutcome, CatalogStoreError>> + Send;

    /// The active version of `kind`, if any.
    fn active(
        &self,
        kind: DocKind,
    ) -> impl Future<Output = Result<Option<CatalogVersionMeta>, CatalogStoreError>> + Send;
}
