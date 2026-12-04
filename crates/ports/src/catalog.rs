//! Price catalog versions and their store (design §8.8).

use std::future::Future;
use std::sync::Arc;

use crate::jobs::{JobError, LeaderLease};
use bytes::Bytes;
use litellm_domain::cost::catalog::CatalogDocument;
use litellm_domain::ids::CatalogVersionId;
use sha2::{Digest, Sha256};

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
    /// [`specs_sha256`] of the specs pinned to the version; with `content_sha256` it identifies it.
    pub specs_sha256: String,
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
    /// The lease is no longer the job's current epoch (or could not be checked); nothing was written.
    #[error("catalog write fenced: {0}")]
    Fenced(JobError),
}

/// A provider spec pinned with a price catalog version (D28): its id, the sha256 of its canonical
/// TOML (`spec_hash`, §7.4.3) and the text it was loaded from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredSpec {
    pub spec_id: String,
    pub spec_hash: [u8; 32],
    pub content: String,
}

/// The digest a version's pinned specs contribute to its identity (D28, E-T11b-1 ③): sha256 over
/// the sorted `spec_id:spec_hash_hex\n` lines; no specs digest to sha256 of the empty string.
pub fn specs_sha256(specs: &[StoredSpec]) -> String {
    let mut lines: Vec<String> = specs
        .iter()
        .map(|s| format!("{}:{}\n", s.spec_id, hex::encode(s.spec_hash)))
        .collect();
    lines.sort();
    hex::encode(Sha256::digest(lines.concat().as_bytes()))
}

/// What a version stores of a document besides its bytes: the digest of the bytes, how many
/// entries it holds and a load report.
#[derive(Debug, Clone, PartialEq)]
pub struct DocumentSummary {
    pub content_sha256: String,
    pub entry_count: usize,
    pub load_report: serde_json::Value,
}

/// Stored catalog versions.
pub trait CatalogStore: Send + Sync {
    /// Loads and verifies one stored catalog document.
    fn load_document(
        &self,
        id: CatalogVersionId,
    ) -> impl Future<Output = Result<Arc<CatalogDocument>, CatalogStoreError>> + Send;

    /// Stores `raw` (already parsed into `doc`) as an embedded version with `specs` pinned, keyed
    /// by its document and spec digests, and activates it when `kind` has no active version. An
    /// active version keeps its document; when its pinned specs differ from `specs`, the version of
    /// that document with `specs` is activated instead (D28). The outcome names the activated
    /// version, else the embedded one. `doc` must be the parse of `raw`.
    fn upsert_embedded(
        &self,
        kind: DocKind,
        raw: &[u8],
        doc: &CatalogDocument,
        specs: &[StoredSpec],
    ) -> impl Future<Output = Result<UpsertOutcome, CatalogStoreError>> + Send;

    /// The active version of `kind`, if any.
    fn active(
        &self,
        kind: DocKind,
    ) -> impl Future<Output = Result<Option<CatalogVersionMeta>, CatalogStoreError>> + Send;

    /// Stores `raw` (the parse of which is `doc`) as a remote version fetched from `url` and
    /// makes it the active version of `kind`, in one transaction that starts with the lease's
    /// fence. A version with the same digest is reused; the previously active one is
    /// deactivated and the global config revision is bumped. The version is keyed by the document
    /// and `specs` digests and `specs` are pinned to it in the same transaction (D28). A stale
    /// lease writes nothing.
    fn insert_and_activate(
        &self,
        lease: &LeaderLease,
        kind: DocKind,
        raw: &[u8],
        doc: &CatalogDocument,
        url: &str,
        specs: &[StoredSpec],
    ) -> impl Future<Output = Result<CatalogVersionId, CatalogStoreError>> + Send;

    /// The verified bytes of version `id` (at most `max_bytes` once decompressed): the digest of
    /// what is returned equals the stored one. For documents other than the price catalog, which
    /// parse them themselves.
    fn load_raw(
        &self,
        id: CatalogVersionId,
        max_bytes: usize,
    ) -> impl Future<Output = Result<Vec<u8>, CatalogStoreError>> + Send;

    /// [`CatalogStore::upsert_embedded`] for a document that pins no specs, described by `summary`
    /// (`raw` must hash to `summary.content_sha256`).
    fn upsert_embedded_raw(
        &self,
        kind: DocKind,
        raw: &[u8],
        summary: &DocumentSummary,
    ) -> impl Future<Output = Result<UpsertOutcome, CatalogStoreError>> + Send;

    /// [`CatalogStore::insert_and_activate`] for a document that pins no specs.
    fn insert_and_activate_raw(
        &self,
        lease: &LeaderLease,
        kind: DocKind,
        raw: &[u8],
        summary: &DocumentSummary,
        url: &str,
    ) -> impl Future<Output = Result<CatalogVersionId, CatalogStoreError>> + Send;

    /// The specs pinned to `version`, by `spec_id`.
    fn specs_of(
        &self,
        version: CatalogVersionId,
    ) -> impl Future<Output = Result<Vec<StoredSpec>, CatalogStoreError>> + Send;
}

/// A catalog document as fetched from a remote source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FetchedCatalog {
    pub bytes: Bytes,
    /// Where the bytes came from; recorded as the version's source URL.
    pub url: String,
}

/// Failure to fetch a catalog document. Messages never contain the URL or response bodies.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CatalogSourceError {
    /// Invalid source configuration (rejected at construction).
    #[error("invalid catalog source configuration: {0}")]
    Config(String),
    /// Transport or policy failure; the reason carries no URL.
    #[error("catalog fetch failed: {0}")]
    Http(String),
    #[error("catalog fetch returned status {0}")]
    Status(u16),
    #[error("catalog document exceeds the size limit")]
    TooLarge,
    #[error("catalog sha256 {actual} does not match the expected {expected}")]
    ChecksumMismatch { expected: String, actual: String },
}

/// A remote origin of catalog documents.
pub trait CatalogSource: Send + Sync {
    fn fetch(&self) -> impl Future<Output = Result<FetchedCatalog, CatalogSourceError>> + Send;
}

/// The refresh schedule of the Anthropic beta header catalog (design §8.23.19): one global row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BetaHeaderSchedule {
    pub interval_hours: u32,
    /// When the leader last tried a fetch, and why it failed, if it did.
    pub last_run_at: Option<jiff::Timestamp>,
    pub last_error: Option<String>,
    pub updated_at: jiff::Timestamp,
}

/// The schedule row and the audited on-demand activation of the beta header catalog.
pub trait BetaHeaderRepo: Send + Sync {
    /// The schedule, `None` when no refresh is scheduled.
    fn schedule(
        &self,
    ) -> impl Future<Output = Result<Option<BetaHeaderSchedule>, CatalogStoreError>> + Send;

    /// Schedules a refresh every `interval_hours` (replacing the earlier interval). A new
    /// schedule starts a fresh cadence: the last attempt is forgotten, so the next poll fetches.
    fn set_schedule(
        &self,
        audit: &crate::tenancy::AuditEntry,
        interval_hours: u32,
    ) -> impl Future<Output = Result<(), CatalogStoreError>> + Send;

    /// Removes the schedule; the job then never fetches. Returns whether there was one.
    fn clear_schedule(
        &self,
        audit: &crate::tenancy::AuditEntry,
    ) -> impl Future<Output = Result<bool, CatalogStoreError>> + Send;

    /// Records the outcome of a fetch attempt, fenced by the lease: a stale lease writes nothing.
    fn record_run(
        &self,
        lease: &LeaderLease,
        at: jiff::Timestamp,
        error: Option<&str>,
    ) -> impl Future<Output = Result<(), CatalogStoreError>> + Send;

    /// Stores `raw` as a remote version fetched from `url` and activates it, audited and with the
    /// global revision bumped (the activation reaches every instance through it).
    fn insert_remote(
        &self,
        audit: &crate::tenancy::AuditEntry,
        raw: &[u8],
        summary: &DocumentSummary,
        url: &str,
    ) -> impl Future<Output = Result<CatalogVersionId, CatalogStoreError>> + Send;
}
