//! Sealing of per-user rows under their organization's data key (design §8.10.9, plan P7 D7):
//! each row has its own random key, wrapped by the organization key.

use std::sync::Arc;
use std::time::Duration;

use litellm_domain::ids::OrgId;
use litellm_ports::secrets::{
    Envelope, OrgDekRepo, OrgRowSealer, OrgSealError, StoredOrgDek, UserSealed,
};
use moka::future::Cache;
use zeroize::Zeroizing;

use crate::config::SnapshotHandle;

/// Seals and opens rows under the data key of an organization. Plaintext keys are held for `ttl`
/// and zeroized when the last holder drops them; they are never logged or rendered.
pub struct OrgSealer<E: Envelope, R: OrgDekRepo> {
    envelope: E,
    repo: R,
    snapshot: SnapshotHandle,
    deks: Cache<OrgId, Arc<E::DataKey>>,
}

impl<E: Envelope, R: OrgDekRepo> OrgSealer<E, R> {
    pub fn new(
        envelope: E,
        repo: R,
        snapshot: SnapshotHandle,
        ttl: Duration,
        capacity: u64,
    ) -> OrgSealer<E, R> {
        OrgSealer {
            envelope,
            repo,
            snapshot,
            deks: Cache::builder()
                .time_to_live(ttl)
                .max_capacity(capacity)
                .build(),
        }
    }

    async fn dek(&self, org: OrgId) -> Result<Arc<E::DataKey>, OrgSealError> {
        self.deks
            .try_get_with(org, self.load(org))
            .await
            .map_err(|e| OrgSealError::clone(&e))
    }

    async fn load(&self, org: OrgId) -> Result<Arc<E::DataKey>, OrgSealError> {
        let stored = match self.repo.get(org).await? {
            Some(stored) => stored,
            None => self.create(org).await?,
        };
        let dek = self
            .envelope
            .unwrap_data_key(&stored.kek_id, &stored.wrapped_dek)?;
        Ok(Arc::new(dek))
    }

    async fn create(&self, org: OrgId) -> Result<StoredOrgDek, OrgSealError> {
        let kek = self
            .snapshot
            .load()
            .global
            .kek
            .as_ref()
            .map(|state| state.active.clone())
            .ok_or(OrgSealError::NoActiveKek)?;
        Ok(self
            .repo
            .get_or_create(org, &kek, || self.envelope.new_wrapped_data_key(&kek))
            .await?)
    }
}

impl<E: Envelope, R: OrgDekRepo> OrgRowSealer for OrgSealer<E, R> {
    async fn seal(
        &self,
        org: OrgId,
        aad: &[u8],
        plain: &[u8],
    ) -> Result<UserSealed, OrgSealError> {
        let dek = self.dek(org).await?;
        let (row_key, dek_wrapped) = self.envelope.new_row_key(&dek, aad)?;
        let ciphertext = self.envelope.seal_with_data_key(&row_key, aad, plain)?;
        Ok(UserSealed {
            ciphertext,
            dek_wrapped,
        })
    }

    async fn open(
        &self,
        org: OrgId,
        aad: &[u8],
        sealed: &UserSealed,
    ) -> Result<Zeroizing<Vec<u8>>, OrgSealError> {
        let dek = self.dek(org).await?;
        let row_key = self
            .envelope
            .unwrap_row_key(&dek, aad, &sealed.dek_wrapped)?;
        Ok(self
            .envelope
            .open_with_data_key(&row_key, aad, &sealed.ciphertext)?)
    }
}
