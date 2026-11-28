//! Utterance vectors of semantic router profiles (design §8.24.2): the embeddings job writes them
//! when a profile is saved or edited, the request path only reads them.

use std::future::Future;

use litellm_domain::ids::RouterProfileId;

use crate::jobs::{LeaderEpoch, LeaderLease};

#[derive(Debug, Clone, PartialEq)]
pub struct StoredVector {
    pub route: String,
    pub utterance_idx: u32,
    pub vector: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RouterEmbeddingError {
    /// A newer leader was elected; nothing was written.
    #[error("leader epoch {mine} is stale, the current epoch is {current}")]
    Fenced {
        mine: LeaderEpoch,
        current: LeaderEpoch,
    },
    #[error("database error: {0}")]
    Db(String),
}

pub trait RouterEmbeddingStore: Send + Sync {
    /// The vectors of `version` of `profile`, in utterance order; empty while they have
    /// not been computed.
    fn load(
        &self,
        profile: RouterProfileId,
        version: u64,
    ) -> impl Future<Output = Result<Vec<StoredVector>, RouterEmbeddingError>> + Send;

    /// The versions of `profile` that have vectors.
    fn ready_versions(
        &self,
        profiles: &[RouterProfileId],
    ) -> impl Future<Output = Result<Vec<(RouterProfileId, u64)>, RouterEmbeddingError>> + Send;

    /// Fenced by `lease`: in one transaction stores `rows` as `version` of `profile` and drops
    /// every other version of it.
    fn replace(
        &self,
        lease: &LeaderLease,
        profile: RouterProfileId,
        version: u64,
        rows: &[StoredVector],
    ) -> impl Future<Output = Result<(), RouterEmbeddingError>> + Send;
}
