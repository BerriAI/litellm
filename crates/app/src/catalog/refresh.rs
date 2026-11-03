//! Leader-elected refresh of the price catalog from a remote source (design §8.8, §8.16).
//!
//! A refresh is all-or-nothing: the document must parse, pass the integrity limits against the
//! active version and then replace it in one fenced transaction. Any failure keeps the last-good
//! version active and is reported as `catalog_refresh_failed: <reason>`.

use std::sync::Arc;
use std::time::Duration;

use litellm_domain::cost::catalog::{IntegrityLimits, check_integrity, parse_document};
use litellm_ports::catalog::{CatalogSource, CatalogStore, DocKind, StoredSpec, specs_sha256};
use litellm_ports::jobs::{JobError, JobName, LeaderLease};

use crate::jobs::{Job, RunFailure, Schedule};

const JOB_NAME: JobName = JobName("catalog_refresh");

/// Periodically fetches the catalog and activates it when it changed and is sound.
#[derive(Debug, Clone)]
pub struct CatalogRefreshJob<S, K> {
    pub source: S,
    pub store: K,
    pub limits: IntegrityLimits,
    pub interval: Duration,
    /// The built-in provider specs pinned with each activated version (D28).
    pub specs: Arc<[StoredSpec]>,
}

impl<S: CatalogSource, K: CatalogStore> CatalogRefreshJob<S, K> {
    async fn refresh(&self, lease: &LeaderLease) -> Result<(), RunFailure> {
        let fetched = self.source.fetch().await.map_err(RunFailure::failed)?;
        let doc = parse_document(&fetched.bytes).map_err(RunFailure::failed)?;
        let active = self.store.active(DocKind::PriceCatalog).await?;
        let previous = active
            .as_ref()
            .map(|meta| usize::try_from(meta.entry_count))
            .transpose()
            .map_err(RunFailure::failed)?;
        check_integrity(&doc, previous, &self.limits).map_err(RunFailure::failed)?;
        let specs = specs_sha256(&self.specs);
        if active.is_some_and(|meta| {
            meta.content_sha256 == doc.content_sha256 && meta.specs_sha256 == specs
        }) {
            tracing::debug!(sha256 = %doc.content_sha256, "catalog_refresh_unchanged");
            return Ok(());
        }
        let id = self
            .store
            .insert_and_activate(
                lease,
                DocKind::PriceCatalog,
                &fetched.bytes,
                &doc,
                &fetched.url,
                &self.specs,
            )
            .await?;
        tracing::info!(version = %id, sha256 = %doc.content_sha256, entries = doc.loaded(), "catalog_refresh_activated");
        Ok(())
    }
}

impl<S: CatalogSource, K: CatalogStore> Job for CatalogRefreshJob<S, K> {
    fn name(&self) -> JobName {
        JOB_NAME
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(self.interval)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        self.refresh(lease)
            .await
            .map_err(|failure| failure.into_job_error("catalog_refresh_failed"))
    }
}
