//! Prompts read from an external repository (design §8.23.1): a periodic sync of the refs a prompt
//! tracks, and a bounded fetch of one ref a request names that is not tracked. The request path
//! reads stored versions only; the network is touched here, never for a tracked ref.

use std::time::Duration;

use litellm_domain::ids::{EventId, PromptId, PromptVersionId};
use litellm_domain::platform::prompt::source::{SourceConfig, valid_ref};
use litellm_domain::platform::prompt::template::{PromptTemplate, VersionOrigin};
use litellm_ports::clock::IdGen;
use litellm_ports::platform::{
    FetchLimits, NetworkScope, PromptRepoError, PromptSource, PromptSourceRepo, PromptVersion,
    SourceError, SourceRequest, SourcedPlacement, SourcedPrompt, SourcedWrite, TemplateEngine,
};
use litellm_ports::tenancy::{AuditActorKind, AuditEntry};
use litellm_util::secret::SecretValue;

use crate::agents::AgentCredentials;

pub const ON_DEMAND_LIMITS: FetchLimits = FetchLimits {
    timeout: Duration::from_secs(3),
    max_bytes: 256 * 1024,
};
const SYSTEM_ACTOR: &str = "prompt_sources";

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PromptSourceError {
    #[error("the prompt has no source")]
    NoSource,
    #[error("the ref is not valid")]
    InvalidRef,
    #[error("the prompt source is unavailable")]
    Unavailable,
    #[error("the source text is not a usable template")]
    InvalidContent,
    #[error("the service is unavailable")]
    Store,
}

impl PromptSourceError {
    /// The word a sync status shows for this failure: fixed text, never what a source answered.
    pub fn code(self) -> &'static str {
        match self {
            PromptSourceError::NoSource => "invalid_source_config",
            PromptSourceError::InvalidRef => "invalid_ref",
            PromptSourceError::Unavailable => "source_unavailable",
            PromptSourceError::InvalidContent => "invalid_content",
            PromptSourceError::Store => "store_failed",
        }
    }
}

impl From<PromptRepoError> for PromptSourceError {
    fn from(error: PromptRepoError) -> PromptSourceError {
        match error {
            PromptRepoError::NotFound => PromptSourceError::NoSource,
            other => {
                tracing::error!(event = "prompt_source_store_failed", detail = %other);
                PromptSourceError::Store
            }
        }
    }
}

/// What one sync pass did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SyncReport {
    pub fetched: usize,
    pub inserted: usize,
    pub failed: usize,
}

/// What one sync pass did for one prompt that tracks refs: `refs` are the refs it tracks,
/// `attempted` the ones read (none when its source configuration does not load), `cause` the
/// first failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptSync {
    pub prompt: PromptId,
    pub refs: usize,
    pub attempted: usize,
    pub inserted: usize,
    pub failed: usize,
    pub cause: Option<PromptSourceError>,
}

pub struct PromptSources<R, S, C, E, G> {
    repo: R,
    source: S,
    credentials: C,
    engine: E,
    ids: G,
    sync_limits: FetchLimits,
}

impl<R, S, C, E, G> PromptSources<R, S, C, E, G>
where
    R: PromptSourceRepo,
    S: PromptSource,
    C: AgentCredentials,
    E: TemplateEngine,
    G: IdGen,
{
    pub fn new(
        repo: R,
        source: S,
        credentials: C,
        engine: E,
        ids: G,
        sync_limits: FetchLimits,
    ) -> PromptSources<R, S, C, E, G> {
        PromptSources {
            repo,
            source,
            credentials,
            engine,
            ids,
            sync_limits,
        }
    }

    fn audit(&self) -> AuditEntry {
        AuditEntry {
            id: EventId::new(self.ids.ulid()),
            actor_kind: AuditActorKind::System,
            actor_id: SYSTEM_ACTOR.to_owned(),
        }
    }

    /// The token of the prompt's credential, only when the credential belongs to the prompt's own
    /// owner; any other credential, or one that cannot be opened, is no token and the fetch fails.
    async fn token(
        &self,
        sourced: &SourcedPrompt,
    ) -> Result<Option<SecretValue>, PromptSourceError> {
        let Some(id) = sourced.credential else {
            return Ok(None);
        };
        self.credentials
            .owner(id)
            .await
            .map_err(|_| PromptSourceError::Unavailable)?
            .filter(|owner| owner.user.is_none() && owner.org == sourced.prompt.owner_org)
            .ok_or(PromptSourceError::Unavailable)?;
        self.credentials
            .open_secret(id)
            .await
            .map(Some)
            .map_err(|_| PromptSourceError::Unavailable)
    }

    fn config(sourced: &SourcedPrompt) -> Result<SourceConfig, PromptSourceError> {
        SourceConfig::from_value(sourced.prompt.source_kind, &sourced.config)
            .map_err(|_| PromptSourceError::NoSource)
    }

    /// The template the source holds at `reference`, compiled once before it is stored.
    async fn read(
        &self,
        sourced: &SourcedPrompt,
        config: &SourceConfig,
        reference: &str,
        limits: FetchLimits,
    ) -> Result<PromptTemplate, PromptSourceError> {
        let token = self.token(sourced).await?;
        let request = SourceRequest {
            config,
            reference,
            token: token.as_ref(),
            network: match sourced.prompt.owner_org {
                Some(_) => NetworkScope::PublicOnly,
                None => NetworkScope::PrivateAllowed,
            },
            limits,
        };
        let template = self.source.fetch(&request).await.map_err(|error| {
            tracing::warn!(event = "prompt_source_fetch_failed", prompt = %sourced.prompt.id, %error);
            match error {
                SourceError::NotTemplate => PromptSourceError::InvalidContent,
                _ => PromptSourceError::Unavailable,
            }
        })?;
        self.engine
            .compile(template.content())
            .map_err(|_| PromptSourceError::InvalidContent)?;
        Ok(template)
    }

    async fn store(
        &self,
        prompt: PromptId,
        config: &SourceConfig,
        reference: &str,
        origin: VersionOrigin,
        template: &PromptTemplate,
    ) -> Result<SourcedWrite, PromptSourceError> {
        Ok(self
            .repo
            .record_sourced_version(
                &self.audit(),
                prompt,
                PromptVersionId::new(self.ids.ulid()),
                SourcedPlacement {
                    environment: &config.environment,
                    source_ref: reference,
                    origin,
                },
                template,
            )
            .await?)
    }

    /// Reads every tracked ref of every sourced prompt and stores a version where the content
    /// changed. A source that fails, or text that is not a template, changes nothing: the versions
    /// already stored keep serving.
    pub async fn sync_once(&self) -> Result<SyncReport, PromptSourceError> {
        let mut report = SyncReport::default();
        for sync in self.sync_each().await? {
            report.fetched += sync.attempted;
            report.inserted += sync.inserted;
            report.failed += sync.failed;
        }
        Ok(report)
    }

    /// [`sync_once`](Self::sync_once) with the outcome of each prompt that tracks a ref, in
    /// prompt order.
    pub async fn sync_each(&self) -> Result<Vec<PromptSync>, PromptSourceError> {
        let mut syncs = Vec::new();
        for sourced in self.repo.all_sourced().await? {
            if sourced.tracked_refs.is_empty() {
                continue;
            }
            syncs.push(self.sync_prompt(&sourced).await);
        }
        Ok(syncs)
    }

    async fn sync_prompt(&self, sourced: &SourcedPrompt) -> PromptSync {
        let mut sync = PromptSync {
            prompt: sourced.prompt.id,
            refs: sourced.tracked_refs.len(),
            attempted: 0,
            inserted: 0,
            failed: 0,
            cause: None,
        };
        let config = match Self::config(sourced) {
            Ok(config) => config,
            Err(error) => {
                sync.failed = sync.refs;
                sync.cause = Some(error);
                return sync;
            }
        };
        for reference in &sourced.tracked_refs {
            sync.attempted += 1;
            let outcome = self
                .read(sourced, &config, reference, self.sync_limits)
                .await;
            let stored = match outcome {
                Ok(template) => {
                    self.store(
                        sourced.prompt.id,
                        &config,
                        reference,
                        VersionOrigin::Sync,
                        &template,
                    )
                    .await
                }
                Err(error) => Err(error),
            };
            match stored {
                Ok(SourcedWrite::Inserted(_)) => sync.inserted += 1,
                Ok(SourcedWrite::Unchanged(_)) => {}
                Err(error) => {
                    sync.failed += 1;
                    sync.cause.get_or_insert(error);
                }
            }
        }
        sync
    }

    /// The version of a sourced prompt at `requested` (the ref a request names, else the prompt's
    /// own). A tracked ref is only read from what sync stored. Any other ref is stored once, after
    /// a bounded fetch, and answered from the store afterwards; a failed fetch never serves another
    /// version.
    pub async fn version_at(
        &self,
        prompt: PromptId,
        requested: Option<&str>,
    ) -> Result<PromptVersion, PromptSourceError> {
        let sourced = self
            .repo
            .sourced(prompt)
            .await?
            .ok_or(PromptSourceError::NoSource)?;
        let config = Self::config(&sourced)?;
        let reference = config.effective_ref(requested).to_owned();
        if !valid_ref(&reference) {
            return Err(PromptSourceError::InvalidRef);
        }
        if let Some(stored) = self
            .repo
            .version_for_ref(prompt, &config.environment, &reference)
            .await?
        {
            return Ok(stored);
        }
        if sourced.tracked_refs.contains(&reference) {
            return Err(PromptSourceError::Unavailable);
        }
        let template = self
            .read(&sourced, &config, &reference, ON_DEMAND_LIMITS)
            .await?;
        match self
            .store(
                prompt,
                &config,
                &reference,
                VersionOrigin::OnDemand,
                &template,
            )
            .await?
        {
            SourcedWrite::Inserted(version) | SourcedWrite::Unchanged(version) => Ok(version),
        }
    }
}

impl<R, S, C, E, G> super::expander::ExternalVersions for PromptSources<R, S, C, E, G>
where
    R: PromptSourceRepo,
    S: PromptSource,
    C: AgentCredentials,
    E: TemplateEngine,
    G: IdGen,
{
    fn version_at<'a>(
        &'a self,
        prompt: PromptId,
        reference: Option<&'a str>,
    ) -> futures_util::future::BoxFuture<'a, Result<PromptVersion, PromptSourceError>> {
        Box::pin(PromptSources::version_at(self, prompt, reference))
    }
}
