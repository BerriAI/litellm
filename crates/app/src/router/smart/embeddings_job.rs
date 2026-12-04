//! The utterance embeddings of semantic router profiles (§8.24.2): after a profile is saved or
//! edited the leader embeds its utterances, never the request path. The calls run as the system
//! team of the profile's owner (the platform's for a gateway-wide profile), so they are admitted,
//! budgeted and billed to the owner.

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use litellm_domain::billing::UsageOrigin;
use litellm_domain::ids::{OrgId, RouterProfileId};
use litellm_domain::smart_routing::profile::{RouterProfileConfig, SemanticCfg};
use litellm_ports::config::RouterProfileRow;
use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use litellm_ports::router_embeddings::{RouterEmbeddingError, RouterEmbeddingStore, StoredVector};
use tokio_util::sync::CancellationToken;

use super::Embedder;
use crate::config::SnapshotHandle;
use crate::jobs::{Job, RunFailure, Schedule};
use crate::subcall::SubCallParent;

const ROUTER_EMBEDDINGS: JobName = JobName("router_embeddings");
const EVENT: &str = "router_embeddings_failed";
/// How often the profiles are looked at for vectors that are missing.
pub const EMBEDDINGS_PERIOD: Duration = Duration::from_secs(15);
const EMBED_TIMEOUT: Duration = Duration::from_secs(60);
const BATCH: usize = 128;

pub struct RouterEmbeddingsJob<S, E> {
    pub snapshot: SnapshotHandle,
    pub store: S,
    pub embedder: E,
}

struct Pending<'a> {
    owner: Option<OrgId>,
    profile: &'a RouterProfileRow,
    cfg: &'a SemanticCfg,
}

impl<S: RouterEmbeddingStore, E: Embedder> RouterEmbeddingsJob<S, E> {
    async fn embed(&self, work: &Pending<'_>) -> Result<Vec<StoredVector>, String> {
        let snapshot = self.snapshot.load();
        let parent = SubCallParent::system(
            &snapshot,
            work.owner,
            UsageOrigin::RouterEmbedding,
            CancellationToken::new(),
            Instant::now() + EMBED_TIMEOUT * 4,
        )
        .map_err(|error| error.to_string())?;
        let utterances: Vec<(&str, &str)> = work
            .cfg
            .routes
            .iter()
            .flat_map(|route| {
                route
                    .utterances
                    .iter()
                    .map(|text| (route.name.as_str(), text.as_str()))
            })
            .collect();
        let mut rows = Vec::with_capacity(utterances.len());
        for chunk in utterances.chunks(BATCH) {
            let texts: Vec<String> = chunk.iter().map(|(_, text)| (*text).to_owned()).collect();
            let reply = self
                .embedder
                .embed(&parent, &work.cfg.embedding_model, texts, EMBED_TIMEOUT)
                .await
                .map_err(|error| error.to_string())?;
            if reply.vectors.len() != chunk.len() {
                return Err("the embedding answer does not match the utterances".to_owned());
            }
            for ((route, _), vector) in chunk.iter().zip(reply.vectors) {
                let utterance_idx =
                    u32::try_from(rows.len()).map_err(|_| "too many utterances".to_owned())?;
                rows.push(StoredVector {
                    route: (*route).to_owned(),
                    utterance_idx,
                    vector,
                });
            }
        }
        Ok(rows)
    }
}

fn semantic_profiles(snapshot: &crate::config::Snapshot) -> Vec<Pending<'_>> {
    let orgs = snapshot
        .orgs
        .values()
        .flat_map(|org| org.router_profiles.iter());
    snapshot
        .global
        .router_profiles
        .iter()
        .chain(orgs)
        .filter_map(|profile| match &profile.config {
            Some(RouterProfileConfig::Semantic(cfg)) => Some(Pending {
                owner: profile.owner_org,
                profile,
                cfg,
            }),
            _ => None,
        })
        .collect()
}

impl<S: RouterEmbeddingStore, E: Embedder> Job for RouterEmbeddingsJob<S, E> {
    fn name(&self) -> JobName {
        ROUTER_EMBEDDINGS
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(EMBEDDINGS_PERIOD)
    }

    /// Runs on every role that serves the inference pipeline it embeds through (the `admin` role
    /// has none), so the roles that register it are the roles that may lead it.
    fn admin_only(&self) -> bool {
        false
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        let snapshot = self.snapshot.load();
        let all = semantic_profiles(&snapshot);
        let ids: Vec<RouterProfileId> = all.iter().map(|work| work.profile.id).collect();
        let ready: BTreeSet<(RouterProfileId, u64)> = self
            .store
            .ready_versions(&ids)
            .await
            .map_err(|error| RunFailure::failed(error).into_job_error(EVENT))?
            .into_iter()
            .collect();
        let mut failed = 0usize;
        for work in all
            .iter()
            .filter(|work| !ready.contains(&(work.profile.id, work.profile.version)))
        {
            let rows = match self.embed(work).await {
                Ok(rows) => rows,
                Err(reason) => {
                    failed += 1;
                    tracing::warn!(event = "router_embeddings_profile_failed", profile = %work.profile.id, %reason);
                    continue;
                }
            };
            match self
                .store
                .replace(lease, work.profile.id, work.profile.version, &rows)
                .await
            {
                Ok(()) => {}
                Err(RouterEmbeddingError::Fenced { mine, current }) => {
                    return Err(JobError::Fenced { mine, current });
                }
                Err(error) => return Err(RunFailure::failed(error).into_job_error(EVENT)),
            }
        }
        if failed == 0 {
            return Ok(());
        }
        let reason = format!("{failed} of {} profiles could not be embedded", all.len());
        Err(RunFailure::failed(reason).into_job_error(EVENT))
    }
}
