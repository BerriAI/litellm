//! Sealing under a team's data key (design §5.3, §8.13, plan D41): the encryption of L2 cache
//! values and of any other team-scoped bytes held outside the database.

use std::sync::Arc;
use std::time::Duration;

use litellm_domain::ids::TeamId;
use litellm_ports::secrets::{Envelope, EnvelopeError, StoredTeamDek, TeamDekError, TeamDekRepo};
use moka::future::Cache;
use zeroize::Zeroizing;

use crate::config::SnapshotHandle;

/// Why bytes could not be sealed or opened. No variant carries key material or plaintext.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SealError {
    /// The configuration snapshot knows no active KEK, so a team key cannot be created.
    #[error("no active kek is known")]
    NoActiveKek,
    #[error("team data key unavailable: {0}")]
    Dek(#[from] TeamDekError),
    #[error("team data key cannot be used: {0}")]
    Envelope(#[from] EnvelopeError),
}

/// Seals and opens bytes under the data key of a team. Plaintext keys are held for `ttl` and
/// zeroized when the last holder drops them; they are never logged or rendered.
pub struct TeamSealer<E: Envelope, R: TeamDekRepo> {
    envelope: E,
    repo: R,
    snapshot: SnapshotHandle,
    deks: Cache<TeamId, Arc<E::DataKey>>,
}

impl<E: Envelope, R: TeamDekRepo> TeamSealer<E, R> {
    pub fn new(
        envelope: E,
        repo: R,
        snapshot: SnapshotHandle,
        ttl: Duration,
        capacity: u64,
    ) -> TeamSealer<E, R> {
        TeamSealer {
            envelope,
            repo,
            snapshot,
            deks: Cache::builder()
                .time_to_live(ttl)
                .max_capacity(capacity)
                .build(),
        }
    }

    /// `plain` sealed under the data key of `team`, bound to `aad`, with a fresh random nonce.
    pub async fn seal(&self, team: TeamId, aad: &[u8], plain: &[u8]) -> Result<Vec<u8>, SealError> {
        let dek = self.dek(team).await?;
        Ok(self.envelope.seal_with_data_key(&dek, aad, plain)?)
    }

    /// The plaintext of `sealed`, which must have been sealed for `team` with the same `aad`.
    pub async fn open(
        &self,
        team: TeamId,
        aad: &[u8],
        sealed: &[u8],
    ) -> Result<Zeroizing<Vec<u8>>, SealError> {
        let dek = self.dek(team).await?;
        Ok(self.envelope.open_with_data_key(&dek, aad, sealed)?)
    }

    async fn dek(&self, team: TeamId) -> Result<Arc<E::DataKey>, SealError> {
        self.deks
            .try_get_with(team, self.load(team))
            .await
            .map_err(|e| SealError::clone(&e))
    }

    /// The stored key of `team` when there is one, otherwise a new one under the active KEK; an
    /// unknown active KEK only matters for the second case.
    async fn load(&self, team: TeamId) -> Result<Arc<E::DataKey>, SealError> {
        let stored = match self.repo.get(team).await? {
            Some(stored) => stored,
            None => self.create(team).await?,
        };
        let dek = self
            .envelope
            .unwrap_data_key(&stored.kek_id, &stored.wrapped_dek)?;
        Ok(Arc::new(dek))
    }

    async fn create(&self, team: TeamId) -> Result<StoredTeamDek, SealError> {
        let kek = self
            .snapshot
            .load()
            .global
            .kek
            .as_ref()
            .map(|state| state.active.clone())
            .ok_or(SealError::NoActiveKek)?;
        Ok(self
            .repo
            .get_or_create(team, &kek, || self.envelope.new_wrapped_data_key(&kek))
            .await?)
    }
}

impl<E: Envelope, R: TeamDekRepo> litellm_ports::blob::ChunkSealer for TeamSealer<E, R> {
    fn seal<'a>(
        &'a self,
        team: TeamId,
        aad: &'a [u8],
        plain: &'a [u8],
    ) -> futures_util::future::BoxFuture<'a, Result<Vec<u8>, litellm_ports::blob::SealFailure>>
    {
        Box::pin(async move {
            TeamSealer::seal(self, team, aad, plain)
                .await
                .map_err(seal_failure)
        })
    }

    fn open<'a>(
        &'a self,
        team: TeamId,
        aad: &'a [u8],
        sealed: &'a [u8],
    ) -> futures_util::future::BoxFuture<'a, Result<Vec<u8>, litellm_ports::blob::SealFailure>>
    {
        Box::pin(async move {
            TeamSealer::open(self, team, aad, sealed)
                .await
                .map(|plain| plain.to_vec())
                .map_err(seal_failure)
        })
    }
}

/// A key that is not wrapped by the active KEK is retryable; every other cause is one failure.
fn seal_failure(error: SealError) -> litellm_ports::blob::SealFailure {
    match error {
        SealError::NoActiveKek | SealError::Dek(TeamDekError::StaleKek) => {
            litellm_ports::blob::SealFailure::StaleKek
        }
        SealError::Dek(_) | SealError::Envelope(_) => litellm_ports::blob::SealFailure::Failed,
    }
}
