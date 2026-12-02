//! The scheduled sync of external-source prompts and what it reports (design §8.23.1 external
//! sources, §8.16 `prompt_external_sync`, §8.11.7 `prompts/sync-status`).
//!
//! The job runs [`PromptSources::sync_each`] on the leader and keeps the last result of every
//! prompt that tracks refs. The status is read back for the prompts the caller may read; a failure
//! shows as a word of a fixed vocabulary, never as what a source answered.

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use litellm_ports::platform::{
    Prompt, PromptRepoError, PromptSource, PromptSourceRepo, PromptSyncRepo, PromptSyncRun,
    PromptSyncState, TemplateEngine,
};
use litellm_ports::tenancy::Actor;

use super::flows::PromptFlows;
use super::service::{AllowedPrompts, PromptError};
use super::sources::PromptSources;
use crate::agents::AgentCredentials;
use crate::jobs::{Job, Schedule};

pub const PROMPT_EXTERNAL_SYNC: JobName = JobName("prompt_external_sync");

/// Reads the tracked refs of every external-source prompt on the instance that leads the job.
pub struct PromptSyncJob<R, S, C, E, G, T, K> {
    sources: PromptSources<R, S, C, E, G>,
    status: T,
    clock: K,
    interval: Duration,
}

impl<R, S, C, E, G, T, K> PromptSyncJob<R, S, C, E, G, T, K> {
    pub fn new(
        sources: PromptSources<R, S, C, E, G>,
        status: T,
        clock: K,
        interval: Duration,
    ) -> Self {
        PromptSyncJob {
            sources,
            status,
            clock,
            interval,
        }
    }
}

impl<R, S, C, E, G, T, K> Job for PromptSyncJob<R, S, C, E, G, T, K>
where
    R: PromptSourceRepo,
    S: PromptSource,
    C: AgentCredentials,
    E: TemplateEngine,
    G: IdGen,
    T: PromptSyncRepo,
    K: Clock,
{
    fn name(&self) -> JobName {
        PROMPT_EXTERNAL_SYNC
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(self.interval)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        let started_at = self.clock.now();
        let syncs =
            self.sources.sync_each().await.map_err(|error| {
                JobError::Job(format!("prompt_external_sync: {}", error.code()))
            })?;
        let finished_at = self.clock.now();
        let mut inserted = 0;
        let mut failed_prompts = 0;
        for sync in &syncs {
            let count = |value: usize| u32::try_from(value).unwrap_or(u32::MAX);
            let run = PromptSyncRun {
                prompt: sync.prompt,
                started_at,
                finished_at,
                refs: count(sync.refs),
                failed_refs: count(sync.failed),
                cause: sync.cause.map(|cause| cause.code()),
            };
            self.status.record_run(lease, &run).await?;
            inserted += sync.inserted;
            failed_prompts += usize::from(sync.failed > 0);
        }
        tracing::info!(
            event = "prompt_external_sync_finished",
            prompts = syncs.len(),
            failed_prompts,
            inserted_versions = inserted
        );
        Ok(())
    }
}

/// One external-source prompt and where its sync stands (`None` until it first ran).
#[derive(Debug, Clone, PartialEq)]
pub struct PromptSyncSource {
    pub prompt: Prompt,
    pub state: Option<PromptSyncState>,
}

pub trait PromptSyncStatusFlows: Send + Sync + 'static {
    fn status(
        &self,
        actor: &Actor,
    ) -> impl Future<Output = Result<Vec<PromptSyncSource>, PromptError>> + Send;
}

/// The sync status of the external-source prompts a caller may read: the prompt service decides
/// which prompts those are, so the status never shows a source the registry would not.
pub struct PromptSyncStatusService<P, T> {
    prompts: Arc<P>,
    status: T,
}

impl<P, T> PromptSyncStatusService<P, T> {
    pub fn new(prompts: Arc<P>, status: T) -> Self {
        PromptSyncStatusService { prompts, status }
    }
}

impl<P: PromptFlows, T: PromptSyncRepo + 'static> PromptSyncStatusFlows
    for PromptSyncStatusService<P, T>
{
    async fn status(&self, actor: &Actor) -> Result<Vec<PromptSyncSource>, PromptError> {
        let sourced: Vec<Prompt> = self
            .prompts
            .list(actor, &AllowedPrompts::Unrestricted)
            .await?
            .into_iter()
            .filter(|prompt| !prompt.source_kind.is_authored())
            .collect();
        let ids: Vec<_> = sourced.iter().map(|prompt| prompt.id).collect();
        let mut standings =
            self.status
                .standings(&ids)
                .await
                .map_err(|error: PromptRepoError| {
                    tracing::error!(event = "prompt_sync_status_failed", %error);
                    PromptError::Unavailable
                })?;
        Ok(sourced
            .into_iter()
            .map(|prompt| {
                let state = standings
                    .iter()
                    .position(|standing| standing.prompt == prompt.id)
                    .map(|at| standings.swap_remove(at).state);
                PromptSyncSource { prompt, state }
            })
            .collect())
    }
}
