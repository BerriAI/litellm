//! Catalog versions of the management API (design §8.8, §8.11.4): reading them, switching the
//! active one of a kind, and fetching the configured remote source on demand.
//!
//! The catalog is platform configuration: every action needs `catalog:read` or `catalog:write` at
//! a global target. A refresh fetches only the source the gateway is configured with (through its
//! URL policy); no URL comes from the caller. A failed refresh leaves the active version alone.

use litellm_domain::authz::{Action, AdminResource};
use litellm_domain::cost::catalog::{IntegrityLimits, check_integrity, parse_document};
use litellm_domain::ids::{CatalogVersionId, EventId};
pub use litellm_ports::catalog::{CatalogOrigin, DocKind};
use litellm_ports::catalog::{CatalogSource, CatalogStore, CatalogStoreError};
use litellm_ports::clock::IdGen;
use litellm_ports::pricing_admin::CatalogAdminRepo;
pub use litellm_ports::pricing_admin::CatalogVersionInfo;
use litellm_ports::tenancy::Actor;

use super::failure::AdminFailure;
use super::pricing::{field, permit_global, pricing_failure, store_failure};
use super::tenancy::audit_entry;

/// What a refresh did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefreshOutcome {
    /// The source serves the document that is active already.
    Unchanged,
    /// The fetched document is now the active price catalog.
    Activated(CatalogVersionId),
}

pub struct CatalogAdmin<R, K, S, G> {
    repo: R,
    store: K,
    /// `None` when the gateway has no remote catalog source configured.
    source: Option<S>,
    limits: IntegrityLimits,
    ids: G,
}

impl<R, K, S, G> CatalogAdmin<R, K, S, G>
where
    R: CatalogAdminRepo,
    K: CatalogStore,
    S: CatalogSource,
    G: IdGen,
{
    pub fn new(repo: R, store: K, source: Option<S>, limits: IntegrityLimits, ids: G) -> Self {
        Self {
            repo,
            store,
            source,
            limits,
            ids,
        }
    }

    fn audit(&self, actor: &Actor) -> litellm_ports::tenancy::AuditEntry {
        audit_entry(actor, EventId::new(self.ids.ulid()))
    }

    pub async fn list(
        &self,
        actor: &Actor,
        kind: Option<DocKind>,
        after: Option<CatalogVersionId>,
        limit: u32,
    ) -> Result<Vec<CatalogVersionInfo>, AdminFailure> {
        permit_global(actor, Action::Read(AdminResource::Catalog))?;
        self.repo
            .list(kind, after, limit)
            .await
            .map_err(pricing_failure)
    }

    pub async fn get(
        &self,
        actor: &Actor,
        id: CatalogVersionId,
    ) -> Result<CatalogVersionInfo, AdminFailure> {
        permit_global(actor, Action::Read(AdminResource::Catalog))?;
        self.repo
            .get(id)
            .await
            .map_err(pricing_failure)?
            .ok_or(AdminFailure::NotFound)
    }

    /// Makes version `id` the active one of `kind`; `kind` must be the kind of the version, and a
    /// price catalog that no longer loads is refused.
    pub async fn activate(
        &self,
        actor: &Actor,
        id: CatalogVersionId,
        kind: DocKind,
    ) -> Result<(), AdminFailure> {
        permit_global(actor, Action::Write(AdminResource::Catalog))?;
        let info = self
            .repo
            .get(id)
            .await
            .map_err(pricing_failure)?
            .ok_or(AdminFailure::NotFound)?;
        if info.doc_kind != kind {
            return Err(field("doc_kind", "the version is of another kind"));
        }
        if kind == DocKind::PriceCatalog {
            self.store
                .load_document(id)
                .await
                .map_err(|error| match error {
                    CatalogStoreError::Corrupt(_) | CatalogStoreError::NotFound(_) => {
                        field("id", "the stored document does not load")
                    }
                    other => store_failure(other),
                })?;
        }
        self.repo
            .activate(&self.audit(actor), id, kind)
            .await
            .map_err(pricing_failure)
    }

    /// Undoes the activation of `id`: the version that was active before it becomes the active
    /// one and is returned. `id` must be the active version of `kind`.
    pub async fn rollback(
        &self,
        actor: &Actor,
        id: CatalogVersionId,
        kind: DocKind,
    ) -> Result<CatalogVersionId, AdminFailure> {
        permit_global(actor, Action::Write(AdminResource::Catalog))?;
        self.repo
            .rollback(&self.audit(actor), id, kind)
            .await
            .map_err(pricing_failure)
    }

    /// Fetches the configured remote source now. The document must parse and pass the integrity
    /// limits against the active version, as in the scheduled refresh; any failure keeps the
    /// active version.
    pub async fn refresh(&self, actor: &Actor) -> Result<RefreshOutcome, AdminFailure> {
        permit_global(actor, Action::Write(AdminResource::Catalog))?;
        let Some(source) = &self.source else {
            return Err(AdminFailure::InvalidRequest {
                reason: "no remote catalog source is configured".to_owned(),
            });
        };
        let failed = |why: &dyn std::fmt::Display| {
            tracing::warn!(error = %why, "the catalog refresh failed");
            AdminFailure::UpstreamUnavailable
        };
        let fetched = source.fetch().await.map_err(|e| failed(&e))?;
        let document = parse_document(&fetched.bytes).map_err(|e| failed(&e))?;
        let active = self
            .store
            .active(DocKind::PriceCatalog)
            .await
            .map_err(store_failure)?;
        let previous = active
            .as_ref()
            .map(|meta| usize::try_from(meta.entry_count))
            .transpose()
            .map_err(|e| failed(&e))?;
        check_integrity(&document, previous, &self.limits).map_err(|e| failed(&e))?;
        if active
            .as_ref()
            .is_some_and(|meta| meta.content_sha256 == document.content_sha256)
        {
            return Ok(RefreshOutcome::Unchanged);
        }
        // The new version keeps the provider specs pinned with the one it replaces.
        let specs = match &active {
            Some(meta) => self.store.specs_of(meta.id).await.map_err(store_failure)?,
            None => Vec::new(),
        };
        self.repo
            .insert_remote(
                &self.audit(actor),
                &fetched.bytes,
                &document,
                &fetched.url,
                &specs,
            )
            .await
            .map(RefreshOutcome::Activated)
            .map_err(pricing_failure)
    }
}

/// What the HTTP layer needs from catalog versions.
pub trait CatalogFlows: Send + Sync + 'static {
    fn list(
        &self,
        actor: &Actor,
        kind: Option<DocKind>,
        after: Option<CatalogVersionId>,
        limit: u32,
    ) -> impl std::future::Future<Output = Result<Vec<CatalogVersionInfo>, AdminFailure>> + Send;

    fn get(
        &self,
        actor: &Actor,
        id: CatalogVersionId,
    ) -> impl std::future::Future<Output = Result<CatalogVersionInfo, AdminFailure>> + Send;

    fn activate(
        &self,
        actor: &Actor,
        id: CatalogVersionId,
        kind: DocKind,
    ) -> impl std::future::Future<Output = Result<(), AdminFailure>> + Send;

    fn rollback(
        &self,
        actor: &Actor,
        id: CatalogVersionId,
        kind: DocKind,
    ) -> impl std::future::Future<Output = Result<CatalogVersionId, AdminFailure>> + Send;

    fn refresh(
        &self,
        actor: &Actor,
    ) -> impl std::future::Future<Output = Result<RefreshOutcome, AdminFailure>> + Send;
}

impl<R, K, S, G> CatalogFlows for CatalogAdmin<R, K, S, G>
where
    R: CatalogAdminRepo + 'static,
    K: CatalogStore + 'static,
    S: CatalogSource + 'static,
    G: IdGen + 'static,
{
    async fn list(
        &self,
        actor: &Actor,
        kind: Option<DocKind>,
        after: Option<CatalogVersionId>,
        limit: u32,
    ) -> Result<Vec<CatalogVersionInfo>, AdminFailure> {
        CatalogAdmin::list(self, actor, kind, after, limit).await
    }

    async fn get(
        &self,
        actor: &Actor,
        id: CatalogVersionId,
    ) -> Result<CatalogVersionInfo, AdminFailure> {
        CatalogAdmin::get(self, actor, id).await
    }

    async fn activate(
        &self,
        actor: &Actor,
        id: CatalogVersionId,
        kind: DocKind,
    ) -> Result<(), AdminFailure> {
        CatalogAdmin::activate(self, actor, id, kind).await
    }

    async fn rollback(
        &self,
        actor: &Actor,
        id: CatalogVersionId,
        kind: DocKind,
    ) -> Result<CatalogVersionId, AdminFailure> {
        CatalogAdmin::rollback(self, actor, id, kind).await
    }

    async fn refresh(&self, actor: &Actor) -> Result<RefreshOutcome, AdminFailure> {
        CatalogAdmin::refresh(self, actor).await
    }
}
