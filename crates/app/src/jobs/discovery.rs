//! Model discovery (design §8.4.2.4, §8.16; plan Task 32, D3): every hour the leader asks each
//! upstream behind a wildcard group that discovers from the provider (`discover` other than
//! `catalog`) for the models it serves and stores them for `/v1/models`. One list call per
//! source, a source being the owner, provider, URL and credential of a deployment: deployments
//! that share one are given its result. An organization's private deployment is listed with its
//! own credential and its models stay with its deployment, so they are shown to that organization
//! only. What an upstream lists is untrusted data: an id that is too long, uses other characters
//! than a model name does, or beyond the per-deployment limit never reaches the store.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use litellm_domain::admission::models::{Discover, ModelGroupKind};
use litellm_domain::ids::{CredentialId, OrgId};
use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use litellm_ports::models::{DiscoveryError, DiscoveryRepo};
use litellm_ports::provider::{
    DeploymentView, ListedModel, ModelListingProvider, ProviderId, ProviderRegistry,
};

use super::{Job, RunFailure, Schedule, Target, targets};
use crate::config::SnapshotHandle;
use crate::inference::CredentialResolver;

const MODEL_DISCOVERY: JobName = JobName("model_discovery");
const EVENT: &str = "model_discovery_failed";

/// How often the models of the upstreams are listed (§8.16).
pub const DISCOVERY_PERIOD: Duration = Duration::from_secs(3600);
/// Longest an upstream may take to list its models.
const LIST_TIMEOUT: Duration = Duration::from_secs(60);
/// Longest model id kept.
pub const MAX_MODEL_ID_BYTES: usize = 256;
/// Most models kept of one deployment; the ids beyond it, in id order, are dropped.
pub const MAX_MODELS_PER_DEPLOYMENT: usize = 1000;
/// What a model name may contain besides ASCII letters and digits.
const NAME_PUNCTUATION: [char; 6] = ['-', '_', '.', ':', '/', '@'];

/// The model ids kept of one upstream's list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SanitizedModels {
    /// Distinct, in id order, at most [`MAX_MODELS_PER_DEPLOYMENT`].
    pub ids: Vec<String>,
    /// Ids refused for their length or characters.
    pub rejected: usize,
    /// Valid ids beyond the limit.
    pub truncated: usize,
}

fn is_model_name(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= MAX_MODEL_ID_BYTES
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || NAME_PUNCTUATION.contains(&c))
}

/// The ids of `listed` that are model names, distinct and bounded in number.
pub fn sanitize_listed(listed: Vec<ListedModel>) -> SanitizedModels {
    let total = listed.len();
    let mut ids: Vec<String> = listed
        .into_iter()
        .map(|model| model.id)
        .filter(|id| is_model_name(id))
        .collect();
    let rejected = total.saturating_sub(ids.len());
    ids.sort();
    ids.dedup();
    let truncated = ids.len().saturating_sub(MAX_MODELS_PER_DEPLOYMENT);
    ids.truncate(MAX_MODELS_PER_DEPLOYMENT);
    SanitizedModels {
        ids,
        rejected,
        truncated,
    }
}

/// What deployments must share to be listed once.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Source {
    owner: Option<OrgId>,
    provider: String,
    url: String,
    credential: Option<CredentialId>,
}

/// Lists the upstream models of wildcard deployments and stores them (leader-elected, admin
/// only).
pub struct ModelDiscovery<R> {
    pub snapshot: SnapshotHandle,
    pub providers: Arc<ProviderRegistry>,
    pub credentials: Arc<dyn CredentialResolver>,
    pub repo: R,
}

/// The models `lister` lists for `target` with the deployment's own credential, checked.
pub(super) async fn list_deployment(
    credentials: &dyn CredentialResolver,
    lister: &dyn ModelListingProvider,
    target: &Target<'_>,
) -> Result<SanitizedModels, String> {
    let base = target.base_url().ok_or("the deployment has no URL")?;
    let row = target.deployment;
    let resolved = credentials
        .resolve(row, None)
        .await
        .map_err(|error| format!("credentials: {error}"))?;
    let view = DeploymentView {
        row,
        captured_model: None,
        base_url: &base,
        provider_params: &row.params.provider,
        flags: None,
    };
    let listed = tokio::time::timeout(LIST_TIMEOUT, lister.list_models(&view, &resolved))
        .await
        .map_err(|_| "the upstream did not answer in time".to_owned())?
        .map_err(|error| format!("{} upstream error", error.class.name()))?;
    Ok(sanitize_listed(listed))
}

type Sources<'a> = BTreeMap<Source, (Arc<dyn ModelListingProvider>, Vec<&'a Target<'a>>)>;

impl<R> ModelDiscovery<R> {
    /// The deployments of the wildcard groups that discover from the provider, by source, for
    /// the providers that list models.
    fn sources<'a>(&self, targets: &'a [Target<'a>]) -> Sources<'a> {
        let mut sources = Sources::new();
        for target in targets {
            let discovers = target.group.kind == ModelGroupKind::Wildcard
                && target
                    .settings
                    .wildcard
                    .as_ref()
                    .is_some_and(|policy| policy.discover != Discover::Catalog);
            let lister = self
                .providers
                .get(&ProviderId(target.deployment.provider.clone()))
                .and_then(|ports| ports.models.clone());
            let (true, Some(lister), Some(url)) = (discovers, lister, target.base_url()) else {
                continue;
            };
            let source = Source {
                owner: target.deployment.owner_org,
                provider: target.deployment.provider.clone(),
                url: url.to_string(),
                credential: target.deployment.credential_id,
            };
            sources
                .entry(source)
                .or_insert_with(|| (lister, Vec::new()))
                .1
                .push(target);
        }
        sources
    }

    /// The models `lister` lists for the first of `members`, checked.
    async fn list(
        &self,
        lister: &dyn ModelListingProvider,
        members: &[&Target<'_>],
    ) -> Result<SanitizedModels, String> {
        let first = members.first().ok_or("a source without a deployment")?;
        list_deployment(self.credentials.as_ref(), lister, first).await
    }
}

impl<R: DiscoveryRepo> ModelDiscovery<R> {
    /// Stores `models` for every deployment of the source; a deposed leader stops the run.
    async fn store(
        &self,
        lease: &LeaderLease,
        members: &[&Target<'_>],
        models: &SanitizedModels,
    ) -> Result<(), RunFailure> {
        for member in members {
            match self
                .repo
                .record(lease, member.deployment.id, &models.ids)
                .await
            {
                Ok(()) => {}
                Err(DiscoveryError::Fenced { mine, current }) => {
                    return Err(RunFailure::Fenced(JobError::Fenced { mine, current }));
                }
                Err(error) => return Err(RunFailure::failed(error)),
            }
        }
        Ok(())
    }
}

impl<R: DiscoveryRepo> Job for ModelDiscovery<R> {
    fn name(&self) -> JobName {
        MODEL_DISCOVERY
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(DISCOVERY_PERIOD)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        let snapshot = self.snapshot.load();
        let all = targets(&snapshot);
        let sources = self.sources(&all);
        let total = sources.len();
        let mut failed = 0usize;
        for (source, (lister, rows)) in &sources {
            let models = match self.list(lister.as_ref(), rows).await {
                Ok(models) => models,
                Err(reason) => {
                    failed += 1;
                    tracing::warn!(event = "model_discovery_source_failed", provider = %source.provider, %reason);
                    continue;
                }
            };
            if models.rejected > 0 || models.truncated > 0 {
                tracing::warn!(
                    event = "model_discovery_untrusted_ids_dropped",
                    provider = %source.provider,
                    rejected = models.rejected,
                    truncated = models.truncated
                );
            }
            self.store(lease, rows, &models)
                .await
                .map_err(|failure| failure.into_job_error(EVENT))?;
        }
        if failed == 0 {
            return Ok(());
        }
        let reason = format!("{failed} of {total} upstreams could not be listed");
        Err(RunFailure::failed(reason).into_job_error(EVENT))
    }
}
