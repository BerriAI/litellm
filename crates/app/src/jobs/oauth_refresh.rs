//! Provider OAuth token refresh (design §8.16, plan P5 Task 16): every minute the leader renews
//! the access token of each `oauth_device` credential that has none stored or less than the
//! refresh window left, and is the only instance that ever uses a refresh token, because a
//! provider that rotates it invalidates the old one for every other instance.
//!
//! A rotated refresh token is persisted (credential version plus one, fenced by the lease) before
//! its access token is stored. A write that fails keeps the new token in memory and is retried
//! first on the next run. A refresh token the provider refuses, which also happens when a leader
//! died between the exchange and the write, sets `reauth_required` and removes the stored
//! token: calls fail closed until an administrator re-authorizes the credential.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::Duration;

use litellm_domain::credential::{
    CredentialKind, CredentialPayload, OauthDevicePayload, credential_aad, parse_payload,
};
use litellm_domain::ids::CredentialId;
use litellm_domain::secret_ref::SecretField;
use litellm_ports::clock::Clock;
use litellm_ports::config::CredentialRow;
use litellm_ports::credentials::{
    OauthCredentialRepo, OauthExchange, OauthExchangeError, OauthExchangeRequest, OauthExchanger,
    OauthFlow, OauthRepoError, OauthTokenStore,
};
use litellm_ports::jobs::{JobError, JobName, LeaderLease};
use litellm_ports::secrets::{Envelope, KekId, KekStore, SealedRecord};
use litellm_util::secret::SecretValue;
use zeroize::Zeroizing;

use super::{Job, RunFailure, Schedule};
use crate::secrets::{OAUTH_REFRESH_WINDOW, OauthTokenVault, oauth_token_ttl};

const OAUTH_REFRESH: JobName = JobName("oauth_refresh");
const OAUTH_REFRESH_PERIOD: Duration = Duration::from_secs(60);
const GITHUB_COPILOT: &str = "github_copilot";
const DEFAULT_LIFETIME: Duration = Duration::from_secs(300);

struct PendingRotation {
    expected_version: u64,
    payload: Zeroizing<Vec<u8>>,
    access_token: SecretValue,
    expires_at: Option<jiff::Timestamp>,
}

enum Handled {
    Refreshed,
    Skipped,
    ReauthRequired,
}

/// Renews provider access tokens (leader-elected, admin only).
pub struct OauthRefreshJob<R, X, S: OauthTokenStore, E: Envelope, K, C> {
    repo: R,
    exchanger: X,
    vault: OauthTokenVault<S, E>,
    envelope: E,
    keks: K,
    clock: C,
    pending: Mutex<BTreeMap<CredentialId, PendingRotation>>,
}

impl<R, X, S, E, K, C> OauthRefreshJob<R, X, S, E, K, C>
where
    R: OauthCredentialRepo,
    X: OauthExchanger,
    S: OauthTokenStore,
    E: Envelope,
    K: KekStore,
    C: Clock,
{
    pub fn new(
        repo: R,
        exchanger: X,
        vault: OauthTokenVault<S, E>,
        envelope: E,
        keks: K,
        clock: C,
    ) -> Self {
        Self {
            repo,
            exchanger,
            vault,
            envelope,
            keks,
            clock,
            pending: Mutex::new(BTreeMap::new()),
        }
    }

    fn pending(&self) -> std::sync::MutexGuard<'_, BTreeMap<CredentialId, PendingRotation>> {
        self.pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn payload_of(&self, row: &CredentialRow) -> Result<OauthDevicePayload, RunFailure> {
        let plaintext = self
            .envelope
            .open(&row.sealed, &credential_aad(row.id))
            .map_err(RunFailure::failed)?;
        match parse_payload(CredentialKind::OauthDevice, &plaintext) {
            Ok(CredentialPayload::OauthDevice(payload)) => Ok(payload),
            Ok(_) => Err(RunFailure::failed("credential payload is not oauth_device")),
            Err(error) => Err(RunFailure::failed(error)),
        }
    }

    fn request_of(
        row: &CredentialRow,
        payload: &OauthDevicePayload,
    ) -> Option<OauthExchangeRequest> {
        let SecretField::Inline(refresh_token) = &payload.refresh_token else {
            return None;
        };
        let flow = if row.allowed_provider.as_deref() == Some(GITHUB_COPILOT) {
            OauthFlow::GithubCopilot
        } else {
            OauthFlow::Standard
        };
        Some(OauthExchangeRequest {
            flow,
            token_endpoint: payload.token_endpoint.clone(),
            client_id: payload.client_id.clone(),
            scopes: payload.scopes.clone(),
            refresh_token: refresh_token.clone(),
        })
    }

    fn lifetime_of(&self, expires_at: Option<jiff::Timestamp>) -> Duration {
        let left = expires_at.map(|at| at.as_second() - self.clock.now().as_second());
        match left {
            None => DEFAULT_LIFETIME,
            Some(seconds) => Duration::from_secs(u64::try_from(seconds).unwrap_or(0).max(1)),
        }
    }

    async fn store_access(
        &self,
        id: CredentialId,
        version: u64,
        key: &SealedRecord,
        token: &SecretValue,
        expires_at: Option<jiff::Timestamp>,
    ) -> Result<(), RunFailure> {
        let ttl = oauth_token_ttl(self.lifetime_of(expires_at));
        self.vault
            .put(id, version, key, token, ttl)
            .await
            .map_err(RunFailure::failed)
    }

    async fn persist(
        &self,
        lease: &LeaderLease,
        id: CredentialId,
        pending: &PendingRotation,
        active: &KekId,
    ) -> Result<(), RunFailure> {
        let sealed = self
            .envelope
            .seal(active, &credential_aad(id), &pending.payload)
            .map_err(RunFailure::failed)?;
        match self
            .repo
            .rotate(lease, id, pending.expected_version, &sealed)
            .await
        {
            Ok(version) => {
                self.store_access(
                    id,
                    version,
                    &sealed,
                    &pending.access_token,
                    pending.expires_at,
                )
                .await
            }
            Err(OauthRepoError::Fenced(fenced)) => Err(RunFailure::Fenced(fenced)),
            Err(OauthRepoError::VersionConflict) => {
                tracing::warn!(event = "oauth_rotation_superseded", credential = %id);
                Ok(())
            }
            Err(other) => Err(RunFailure::failed(other)),
        }
    }

    async fn retry_pending(
        &self,
        lease: &LeaderLease,
        active: &KekId,
    ) -> Result<usize, RunFailure> {
        let ids: Vec<CredentialId> = self.pending().keys().copied().collect();
        let mut failed = 0;
        for id in ids {
            let Some(held) = self.pending().remove(&id) else {
                continue;
            };
            match self.persist(lease, id, &held, active).await {
                Ok(()) => {}
                Err(fenced @ RunFailure::Fenced(_)) => return Err(fenced),
                Err(RunFailure::Failed(reason)) => {
                    failed += 1;
                    tracing::error!(event = "oauth_rotation_retry_failed", credential = %id, %reason);
                    self.pending().insert(id, held);
                }
            }
        }
        Ok(failed)
    }

    async fn handle(
        &self,
        row: &CredentialRow,
        lease: &LeaderLease,
        active: &KekId,
    ) -> Result<Handled, RunFailure> {
        if self.pending().contains_key(&row.id) {
            return Ok(Handled::Skipped);
        }
        if !self
            .vault
            .due(row, OAUTH_REFRESH_WINDOW)
            .await
            .map_err(RunFailure::failed)?
        {
            return Ok(Handled::Skipped);
        }
        self.repo
            .ensure_leader(lease)
            .await
            .map_err(|error| match error {
                OauthRepoError::Fenced(fenced) => RunFailure::Fenced(fenced),
                other => RunFailure::failed(other),
            })?;
        let payload = self.payload_of(row)?;
        let Some(request) = Self::request_of(row, &payload) else {
            return Err(RunFailure::failed(
                "oauth_device refresh tokens must be inline to be rotated",
            ));
        };
        let exchange = match self.exchanger.exchange(&request).await {
            Ok(exchange) => exchange,
            Err(OauthExchangeError::InvalidGrant) => {
                return self.require_reauth(row, lease).await;
            }
            Err(OauthExchangeError::Unavailable(reason)) => {
                return Err(RunFailure::failed(reason));
            }
        };
        let OauthExchange {
            access_token,
            expires_at,
            rotated_refresh_token,
        } = exchange;
        let Some(rotated) = rotated_refresh_token else {
            self.store_access(row.id, row.version, &row.sealed, &access_token, expires_at)
                .await?;
            return Ok(Handled::Refreshed);
        };
        let held = PendingRotation {
            expected_version: row.version,
            payload: rotated_payload(&payload, &rotated)?,
            access_token,
            expires_at,
        };
        match self.persist(lease, row.id, &held, active).await {
            Ok(()) => Ok(Handled::Refreshed),
            Err(error) => {
                if !matches!(error, RunFailure::Fenced(_)) {
                    self.pending().insert(row.id, held);
                }
                Err(error)
            }
        }
    }

    async fn require_reauth(
        &self,
        row: &CredentialRow,
        lease: &LeaderLease,
    ) -> Result<Handled, RunFailure> {
        match self.repo.require_reauth(lease, row.id, row.version).await {
            Ok(_) => {}
            Err(OauthRepoError::Fenced(fenced)) => return Err(RunFailure::Fenced(fenced)),
            Err(other) => return Err(RunFailure::failed(other)),
        }
        self.vault
            .remove(row.id, row.version)
            .await
            .map_err(RunFailure::failed)?;
        tracing::error!(event = "oauth_reauth_required", credential = %row.id);
        Ok(Handled::ReauthRequired)
    }
}

fn rotated_payload(
    payload: &OauthDevicePayload,
    rotated: &SecretValue,
) -> Result<Zeroizing<Vec<u8>>, RunFailure> {
    let json = serde_json::json!({
        "client_id": payload.client_id,
        "token_endpoint": payload.token_endpoint,
        "refresh_token": rotated.expose(),
        "scopes": payload.scopes,
    });
    serde_json::to_vec(&json)
        .map(Zeroizing::new)
        .map_err(RunFailure::failed)
}

impl<R, X, S, E, K, C> Job for OauthRefreshJob<R, X, S, E, K, C>
where
    R: OauthCredentialRepo,
    X: OauthExchanger,
    S: OauthTokenStore,
    E: Envelope,
    K: KekStore,
    C: Clock,
{
    fn name(&self) -> JobName {
        OAUTH_REFRESH
    }

    fn schedule(&self) -> Schedule {
        Schedule::Every(OAUTH_REFRESH_PERIOD)
    }

    fn admin_only(&self) -> bool {
        true
    }

    async fn run_once(&self, lease: &LeaderLease) -> Result<(), JobError> {
        let outcome = self.refresh_all(lease).await;
        match outcome {
            Ok(0) => Ok(()),
            Ok(failed) => Err(RunFailure::failed(format!("{failed} credentials failed"))
                .into_job_error("oauth_refresh_failed")),
            Err(error) => Err(error.into_job_error("oauth_refresh_failed")),
        }
    }
}

impl<R, X, S, E, K, C> OauthRefreshJob<R, X, S, E, K, C>
where
    R: OauthCredentialRepo,
    X: OauthExchanger,
    S: OauthTokenStore,
    E: Envelope,
    K: KekStore,
    C: Clock,
{
    async fn refresh_all(&self, lease: &LeaderLease) -> Result<usize, RunFailure> {
        let active = self.keks.state().await?.active;
        let mut failed = self.retry_pending(lease, &active).await?;
        let rows = self.repo.refreshable().await.map_err(|error| match error {
            OauthRepoError::Fenced(fenced) => RunFailure::Fenced(fenced),
            other => RunFailure::failed(other),
        })?;
        let (mut refreshed, mut reauth) = (0usize, 0usize);
        for row in &rows {
            match self.handle(row, lease, &active).await {
                Ok(Handled::Refreshed) => refreshed += 1,
                Ok(Handled::ReauthRequired) => reauth += 1,
                Ok(Handled::Skipped) => {}
                Err(fenced @ RunFailure::Fenced(_)) => return Err(fenced),
                Err(RunFailure::Failed(reason)) => {
                    failed += 1;
                    tracing::error!(
                        event = "oauth_refresh_credential_failed",
                        credential = %row.id,
                        %reason
                    );
                }
            }
        }
        tracing::debug!(
            event = "oauth_refresh_run",
            credentials = rows.len(),
            refreshed,
            reauth_required = reauth,
            failed
        );
        Ok(failed)
    }
}
