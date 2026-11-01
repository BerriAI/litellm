//! Leader-elected refresh of the price catalog from a remote source (design §8.8, §8.16).
//!
//! A refresh is all-or-nothing: the document must parse, pass the integrity limits against the
//! active version and then replace it in one fenced transaction. Any failure keeps the last-good
//! version active and is reported as `catalog_refresh_failed: <reason>`.

use std::time::Duration;

use litellm_domain::cost::catalog::{IntegrityLimits, check_integrity, parse_document};
use litellm_ports::catalog::{CatalogSource, CatalogStore, CatalogStoreError, DocKind};
use litellm_ports::jobs::{JobError, JobName, LeaderLease};

use crate::jobs::{Job, Schedule};

const JOB_NAME: JobName = JobName("catalog_refresh");

/// Periodically fetches the catalog and activates it when it changed and is sound.
#[derive(Debug, Clone)]
pub struct CatalogRefreshJob<S, K> {
    pub source: S,
    pub store: K,
    pub limits: IntegrityLimits,
    pub interval: Duration,
}

impl<S: CatalogSource, K: CatalogStore> CatalogRefreshJob<S, K> {
    async fn refresh(&self, lease: &LeaderLease) -> Result<(), RefreshFailure> {
        let fetched = self
            .source
            .fetch()
            .await
            .map_err(|e| RefreshFailure::Failed(e.to_string()))?;
        let doc =
            parse_document(&fetched.bytes).map_err(|e| RefreshFailure::Failed(e.to_string()))?;
        let active = self.store.active(DocKind::PriceCatalog).await?;
        let previous = active
            .as_ref()
            .map(|meta| usize::try_from(meta.entry_count))
            .transpose()
            .map_err(|e| RefreshFailure::Failed(e.to_string()))?;
        check_integrity(&doc, previous, &self.limits)
            .map_err(|e| RefreshFailure::Failed(e.to_string()))?;
        if active.is_some_and(|meta| meta.content_sha256 == doc.content_sha256) {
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
        match self.refresh(lease).await {
            Ok(()) => Ok(()),
            // A deposed leader gives its lease up; that is not a refresh failure.
            Err(RefreshFailure::Fenced(fenced)) => Err(fenced),
            Err(RefreshFailure::Failed(reason)) => {
                tracing::error!(event = "catalog_refresh_failed", %reason);
                Err(JobError::Job(format!("catalog_refresh_failed: {reason}")))
            }
        }
    }
}

enum RefreshFailure {
    Fenced(JobError),
    Failed(String),
}

impl From<CatalogStoreError> for RefreshFailure {
    fn from(error: CatalogStoreError) -> Self {
        match error {
            CatalogStoreError::Fenced(fenced @ JobError::Fenced { .. }) => Self::Fenced(fenced),
            other => Self::Failed(other.to_string()),
        }
    }
}
