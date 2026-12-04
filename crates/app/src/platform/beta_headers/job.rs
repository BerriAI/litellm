//! The scheduled refresh of the beta header catalog (design §8.16, §8.23.19). The job wakes every
//! `poll` and fetches only when a schedule row exists and one interval has passed since the last
//! attempt; without a schedule it never fetches. The attempt and its outcome are written to the
//! schedule row under the lease, so every instance reports the same last and next run.

use std::time::Duration;

use litellm_ports::catalog::{BetaHeaderRepo, CatalogSource, CatalogStore, DocKind};
use litellm_ports::clock::Clock;
use litellm_ports::jobs::{JobError, JobName, LeaderLease};

use super::{BetaHeaderLimits, fetch_candidate, next_run, summary_of};
use crate::jobs::{Job, RunFailure, Schedule};

const JOB_NAME: JobName = JobName("beta_headers_refresh");

pub struct BetaHeadersRefreshJob<S, K, R, C> {
    pub source: S,
    pub store: K,
    pub repo: R,
    pub clock: C,
    /// How often the schedule row is looked at.
    pub poll: Duration,
    pub limits: BetaHeaderLimits,
}

impl<S, K, R, C> BetaHeadersRefreshJob<S, K, R, C>
where
    S: CatalogSource,
    K: CatalogStore,
    R: BetaHeaderRepo,
    C: Clock,
{
    async fn refresh(&self, lease: &LeaderLease) -> Result<(), RunFailure> {
        let active = self.store.active(DocKind::BetaHeaders).await?;
        let previous = active
            .as_ref()
            .map(|meta| usize::try_from(meta.entry_count))
            .transpose()
            .map_err(RunFailure::failed)?;
        let candidate = fetch_candidate(&self.source, previous, self.limits)
            .await
            .map_err(RunFailure::failed)?;
        if active.is_some_and(|meta| meta.content_sha256 == candidate.catalog.content_sha256()) {
            tracing::debug!(sha256 = %candidate.catalog.content_sha256(), "beta_headers_unchanged");
            return Ok(());
        }
        let id = self
            .store
            .insert_and_activate_raw(
                lease,
                DocKind::BetaHeaders,
                &candidate.raw,
                &summary_of(&candidate.catalog),
                &candidate.url,
            )
            .await?;
        tracing::info!(version = %id, sha256 = %candidate.catalog.content_sha256(), "beta_headers_activated");
        Ok(())
    }

    async fn run(&self, lease: &LeaderLease) -> Result<(), RunFailure> {
        let Some(schedule) = self.repo.schedule().await? else {
            return Ok(());
        };
        let now = self.clock.now();
        if now < next_run(&schedule) {
            return Ok(());
        }
        let outcome = self.refresh(lease).await;
        let error = match &outcome {
            Err(RunFailure::Failed(reason)) => Some(reason.as_str()),
            _ => None,
        };
        if !matches!(outcome, Err(RunFailure::Fenced(_))) {
            self.repo.record_run(lease, now, error).await?;
        }
        outcome
    }
}

impl<S, K, R, C> Job for BetaHeadersRefreshJob<S, K, R, C>
where
    S: CatalogSource,
    K: CatalogStore,
    R: BetaHeaderRepo,
    C: Clock,
{
    fn name(&self) -> JobName {
        JOB_NAME
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(self.poll)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        self.run(lease)
            .await
            .map_err(|failure| failure.into_job_error("beta_headers_refresh_failed"))
    }
}
