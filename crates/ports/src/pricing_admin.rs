//! Price override documents, cost adjustments and catalog versions as the management API edits
//! them (design §8.8, §8.11.4). Every write runs in one transaction with its audit row and the
//! bump of the global configuration revision.

use std::future::Future;

use litellm_domain::cost::catalog::CatalogDocument;
use litellm_domain::ids::{CatalogVersionId, ModelGroupId, OrgId};
use rust_decimal::Decimal;
use serde_json::{Map, Value};
use ulid::Ulid;

use crate::catalog::{CatalogOrigin, DocKind, StoredSpec};
use crate::tenancy::AuditEntry;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PricingAdminError {
    #[error("not found")]
    NotFound,
    /// A price override entry of this key exists already.
    #[error("the entry exists already")]
    AlreadyExists,
    /// The row is not at the version the caller read.
    #[error("the row changed since it was read")]
    VersionConflict,
    /// The value is not acceptable; `path` names the field.
    #[error("`{path}`: {reason}")]
    Invalid { path: &'static str, reason: String },
    /// The version belongs to another kind of document than the request named.
    #[error("the version is a document of another kind")]
    KindMismatch,
    /// A rollback names a version that is not the active one.
    #[error("the version is not the active one")]
    NotActive,
    /// A rollback finds no earlier active version of the kind.
    #[error("no earlier version was active")]
    NoPrevious,
    #[error("database error: {0}")]
    Persistence(String),
}

/// One immutable `price_override_versions` row.
#[derive(Debug, Clone, PartialEq)]
pub struct OverrideDocument {
    pub revision: u64,
    pub content: Value,
}

/// What a write does to one entry of `model_price_overrides`.
#[derive(Debug, Clone, PartialEq)]
pub enum EntryChange {
    /// Adds the entry; the key must not exist.
    Create(Map<String, Value>),
    /// Sets the given fields of the entry, a `null` removes a field; the entry must exist.
    Merge(Map<String, Value>),
    /// Removes the entry; it must exist.
    Remove,
}

/// Checks an entry as it will be stored (after a merge), returning why it is not acceptable.
pub type EntryCheck<'a> = &'a (dyn Fn(&Map<String, Value>) -> Result<(), String> + Send + Sync);

/// The price override versions. The writers of the table (sandbox profiles, MCP tool prices and
/// this one) serialize on one advisory lock and each publishes the next revision from the newest.
pub trait PriceOverrideRepo: Send + Sync {
    /// The newest revision.
    fn latest(&self) -> impl Future<Output = Result<OverrideDocument, PricingAdminError>> + Send;

    /// The content of `revision`, `None` when there is no such revision.
    fn at_revision(
        &self,
        revision: u64,
    ) -> impl Future<Output = Result<Option<Value>, PricingAdminError>> + Send;

    /// Publishes the next revision with `change` applied to the entry `key` of `org` (the
    /// gateway-wide entries when `None`), and returns it. The merge happens under the lock on the
    /// newest content, so two writers of different keys both land in the final document.
    fn change_entry(
        &self,
        audit: &AuditEntry,
        org: Option<OrgId>,
        key: &str,
        change: EntryChange,
        check: EntryCheck<'_>,
    ) -> impl Future<Output = Result<u64, PricingAdminError>> + Send;

    /// Whether `org` has a live private deployment the entry `key` prices: one whose upstream
    /// model is `key`, or `<provider>/<upstream model>` is.
    fn org_deployment_priced_by(
        &self,
        org: OrgId,
        key: &str,
    ) -> impl Future<Output = Result<bool, PricingAdminError>> + Send;

    /// The live group `group`: its owner organization and the provider of the first live
    /// deployment of that same owner serving `model` (`<model>` or `<provider>/<model>`), the
    /// provider a call to that group is settled under, which selects the cost adjustment that
    /// applies to it. `None` when there is no such group. The caller must check it may see the
    /// owner before it uses or reveals anything of the answer.
    fn group_serving(
        &self,
        group: ModelGroupId,
        model: &str,
    ) -> impl Future<Output = Result<Option<GroupServing>, PricingAdminError>> + Send;
}

/// What [`PriceOverrideRepo::group_serving`] reads of a model group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupServing {
    /// The organization the group is private to; `None` for a gateway-wide group.
    pub owner: Option<OrgId>,
    /// The provider serving the model, `None` when no live deployment of the owner serves it.
    pub provider: Option<String>,
}

/// What a cost adjustment applies to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdjustmentTarget {
    Provider(String),
    ModelGroup(ModelGroupId),
}

#[derive(Debug, Clone, PartialEq)]
pub struct CostAdjustment {
    pub id: Ulid,
    pub target: AdjustmentTarget,
    pub margin: Decimal,
    pub discount: Decimal,
    pub effective_from: jiff::Timestamp,
    pub effective_to: Option<jiff::Timestamp>,
    /// The price override version the last write published; it holds a snapshot of every live
    /// adjustment, so a cost can be recomputed under it.
    pub overrides_revision: u64,
    pub created_by: String,
    pub version: u64,
    pub created_at: jiff::Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NewCostAdjustment {
    pub id: Ulid,
    pub target: AdjustmentTarget,
    pub margin: Decimal,
    pub discount: Decimal,
    pub effective_from: jiff::Timestamp,
    pub effective_to: Option<jiff::Timestamp>,
    pub created_by: String,
}

/// The fields an update sets; the target never changes.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CostAdjustmentPatch {
    pub margin: Option<Decimal>,
    pub discount: Option<Decimal>,
    pub effective_from: Option<jiff::Timestamp>,
    /// `Some(None)` removes the end of the interval.
    pub effective_to: Option<Option<jiff::Timestamp>>,
}

/// Cost adjustments: rows with a version, each write publishing a price override version.
pub trait CostAdjustmentRepo: Send + Sync {
    /// The live adjustments after `after`, ordered by id.
    fn list(
        &self,
        after: Option<Ulid>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<CostAdjustment>, PricingAdminError>> + Send;

    fn get(
        &self,
        id: Ulid,
    ) -> impl Future<Output = Result<Option<CostAdjustment>, PricingAdminError>> + Send;

    /// Fails with `Invalid` when the interval overlaps a live adjustment of the same target.
    fn create(
        &self,
        audit: &AuditEntry,
        new: &NewCostAdjustment,
    ) -> impl Future<Output = Result<CostAdjustment, PricingAdminError>> + Send;

    fn update(
        &self,
        audit: &AuditEntry,
        id: Ulid,
        expected_version: u64,
        patch: &CostAdjustmentPatch,
    ) -> impl Future<Output = Result<CostAdjustment, PricingAdminError>> + Send;

    /// Soft-deletes the adjustment; the row keeps pointing at the version it was last written in.
    fn delete(
        &self,
        audit: &AuditEntry,
        id: Ulid,
    ) -> impl Future<Output = Result<(), PricingAdminError>> + Send;
}

/// A stored catalog version as listed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogVersionInfo {
    pub id: CatalogVersionId,
    pub doc_kind: DocKind,
    pub content_sha256: String,
    pub specs_sha256: String,
    pub entry_count: u32,
    pub source: CatalogOrigin,
    pub is_active: bool,
    pub created_at: jiff::Timestamp,
    pub activated_at: Option<jiff::Timestamp>,
}

/// Catalog versions: reading them and switching the active one of a kind.
pub trait CatalogAdminRepo: Send + Sync {
    /// The versions of `kind` (all kinds when `None`) after `after`, ordered by id.
    fn list(
        &self,
        kind: Option<DocKind>,
        after: Option<CatalogVersionId>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<CatalogVersionInfo>, PricingAdminError>> + Send;

    fn get(
        &self,
        id: CatalogVersionId,
    ) -> impl Future<Output = Result<Option<CatalogVersionInfo>, PricingAdminError>> + Send;

    /// Makes `id` the active version of `kind` and bumps the global revision; `KindMismatch` when
    /// `id` is a document of another kind. Activating the active version changes nothing.
    fn activate(
        &self,
        audit: &AuditEntry,
        id: CatalogVersionId,
        kind: DocKind,
    ) -> impl Future<Output = Result<(), PricingAdminError>> + Send;

    /// `id` must be the active version of `kind`; the version that was active before it becomes
    /// the active one, and its id is returned.
    fn rollback(
        &self,
        audit: &AuditEntry,
        id: CatalogVersionId,
        kind: DocKind,
    ) -> impl Future<Output = Result<CatalogVersionId, PricingAdminError>> + Send;

    /// Stores `raw` (the bytes `doc` was parsed from) as a remote version fetched from `url` and
    /// activates it as the price catalog, with `specs` pinned.
    fn insert_remote(
        &self,
        audit: &AuditEntry,
        raw: &[u8],
        doc: &CatalogDocument,
        url: &str,
        specs: &[StoredSpec],
    ) -> impl Future<Output = Result<CatalogVersionId, PricingAdminError>> + Send;
}
