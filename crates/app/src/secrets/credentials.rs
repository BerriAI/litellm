//! Credential use cases: validate, envelope-encrypt, store and open (design §8.13, §7.3.5).

use std::sync::Arc;
use std::time::Duration;

use litellm_domain::credential::{
    CredentialError, CredentialKind, CredentialPayload, credential_aad, parse_payload,
    validate_allowed_origins, validate_scope,
};
use litellm_domain::ids::{CredentialId, UserId};
use litellm_ports::config::{ConfigScope, CredentialRow};
use litellm_ports::credentials::{
    AuditedCredentialRepo, CredentialOwner, CredentialRepo, CredentialRepoError, NewCredential,
    OauthTokenStore, OauthTokenStoreError,
};
use litellm_ports::secrets::{Envelope, EnvelopeError, KekId, SealedRecord};
use litellm_ports::tenancy::AuditEntry;
use litellm_util::secret::SecretValue;
use ulid::Ulid;
use zeroize::Zeroizing;

use super::PlaintextCache;

/// Why a credential use case failed. No variant carries payload bytes.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CredentialServiceError {
    /// The submitted payload is malformed or not allowed in the requested scope; nothing was
    /// written.
    #[error("credential rejected: {0}")]
    Validation(CredentialError),
    #[error("credential encryption failed: {0}")]
    Envelope(#[from] EnvelopeError),
    #[error("credential storage failed: {0}")]
    Repo(#[from] CredentialRepoError),
    /// A stored payload decrypted but does not parse as its kind.
    #[error("stored credential payload is invalid: {0}")]
    Payload(CredentialError),
}

/// Creates, updates and opens credentials. Payloads are validated before they are sealed and
/// sealed before they reach the repository, so plaintext never leaves this type except through
/// [`CredentialService::open`].
pub struct CredentialService<R: CredentialRepo, E: Envelope> {
    repo: R,
    envelope: E,
    cache: Arc<PlaintextCache>,
}

impl<R: CredentialRepo, E: Envelope> CredentialService<R, E> {
    pub fn new(repo: R, envelope: E, cache: Arc<PlaintextCache>) -> Self {
        Self {
            repo,
            envelope,
            cache,
        }
    }

    /// Validates `payload_json` for `kind` and `scope`, seals it under `active_kek` and stores
    /// it as a new credential bound to `allowed_origins` (an integration secret must name at
    /// least one https origin or host suffix). Fails with `Repo(CredentialRepoError::StaleKek)`, writing
    /// nothing, when `active_kek` is not the active KEK in `kek_state` (a rotation activated
    /// after the caller's snapshot was loaded, D42); the caller retries after its snapshot
    /// reloads.
    #[allow(clippy::too_many_arguments)] // distinct inputs (owner, name, kind, payload, origins, KEK) the credential is validated against
    pub async fn create(
        &self,
        scope: ConfigScope,
        owner_user: Option<UserId>,
        name: &str,
        kind: CredentialKind,
        payload_json: &[u8],
        allowed_origins: Vec<String>,
        active_kek: &KekId,
    ) -> Result<CredentialId, CredentialServiceError> {
        let new = self.prepare_new(
            scope,
            owner_user,
            name,
            kind,
            payload_json,
            None,
            allowed_origins,
            active_kek,
        )?;
        self.repo.insert(&new).await?;
        Ok(new.id)
    }

    /// Validates and seals a credential for storage; nothing is written. A caller that stores the
    /// row inside a transaction of its own (a promoted OAuth client) writes the returned record.
    #[allow(clippy::too_many_arguments)] // the same inputs as `create` plus the provider binding
    pub fn prepare_new(
        &self,
        scope: ConfigScope,
        owner_user: Option<UserId>,
        name: &str,
        kind: CredentialKind,
        payload_json: &[u8],
        allowed_provider: Option<String>,
        allowed_origins: Vec<String>,
        active_kek: &KekId,
    ) -> Result<NewCredential, CredentialServiceError> {
        validate(kind, payload_json, &scope, owner_user)?;
        validate_allowed_origins(kind, &allowed_origins)
            .map_err(CredentialServiceError::Validation)?;
        let id = CredentialId::new(Ulid::new());
        let sealed = self
            .envelope
            .seal(active_kek, &credential_aad(id), payload_json)?;
        Ok(NewCredential {
            id,
            scope,
            owner_user,
            name: name.to_owned(),
            kind,
            allowed_provider,
            allowed_origins,
            sealed,
        })
    }

    /// Replaces the payload of `id` if it is still at `expected_version` and stored with
    /// exactly the `scope`, `owner_user` and `kind` the payload was validated against (any
    /// mismatch is `VersionConflict`), then drops every cached plaintext of the credential.
    /// Returns the new version. `active_kek` is checked as in [`CredentialService::create`]
    /// (`Repo(StaleKek)`, D42).
    #[allow(clippy::too_many_arguments)] // distinct inputs (id, version, owner, kind, payload, KEK) the update is checked against
    pub async fn update_payload(
        &self,
        id: CredentialId,
        expected_version: u64,
        kind: CredentialKind,
        scope: ConfigScope,
        owner_user: Option<UserId>,
        payload_json: &[u8],
        active_kek: &KekId,
    ) -> Result<u64, CredentialServiceError> {
        validate(kind, payload_json, &scope, owner_user)?;
        let sealed = self
            .envelope
            .seal(active_kek, &credential_aad(id), payload_json)?;
        let version = self
            .repo
            .replace_sealed(
                id,
                expected_version,
                &CredentialOwner {
                    scope,
                    owner_user,
                    kind,
                },
                &sealed,
            )
            .await?;
        self.cache.evict_credential(id).await;
        Ok(version)
    }

    /// Decrypts and parses the payload of `row`; plaintext is cached per `(id, version)`. Opening
    /// a row from a stale snapshot can re-cache an old version until the cache TTL; that entry
    /// is never served for the new version.
    pub async fn open(
        &self,
        row: &CredentialRow,
    ) -> Result<CredentialPayload, CredentialServiceError> {
        let plaintext = match self.cache.get(row.id, row.version).await {
            Some(hit) => hit,
            None => {
                let opened: Zeroizing<Vec<u8>> =
                    self.envelope.open(&row.sealed, &credential_aad(row.id))?;
                let shared = Arc::new(opened);
                self.cache
                    .insert(row.id, row.version, Arc::clone(&shared))
                    .await;
                shared
            }
        };
        parse_payload(row.kind, &plaintext).map_err(CredentialServiceError::Payload)
    }
}

impl<R: AuditedCredentialRepo, E: Envelope> CredentialService<R, E> {
    /// [`CredentialService::create`] for the management API: the credential is bound to
    /// `allowed_provider` and its audit row is written in the same transaction.
    #[allow(clippy::too_many_arguments)] // the inputs of `create`, the provider binding and the audit record
    pub async fn create_audited(
        &self,
        audit: &AuditEntry,
        scope: ConfigScope,
        name: &str,
        kind: CredentialKind,
        payload_json: &[u8],
        allowed_provider: Option<String>,
        allowed_origins: Vec<String>,
        active_kek: &KekId,
    ) -> Result<CredentialId, CredentialServiceError> {
        let new = self.prepare_new(
            scope,
            None,
            name,
            kind,
            payload_json,
            allowed_provider,
            allowed_origins,
            active_kek,
        )?;
        self.repo.insert_audited(audit, &new).await?;
        Ok(new.id)
    }

    /// [`CredentialService::update_payload`] with the audit row in the same transaction.
    #[allow(clippy::too_many_arguments)] // the inputs of `update_payload` and the audit record
    pub async fn update_payload_audited(
        &self,
        audit: &AuditEntry,
        id: CredentialId,
        expected_version: u64,
        kind: CredentialKind,
        scope: ConfigScope,
        payload_json: &[u8],
        active_kek: &KekId,
    ) -> Result<u64, CredentialServiceError> {
        validate(kind, payload_json, &scope, None)?;
        let sealed = self
            .envelope
            .seal(active_kek, &credential_aad(id), payload_json)?;
        let version = self
            .repo
            .replace_sealed_audited(
                audit,
                id,
                expected_version,
                &CredentialOwner {
                    scope,
                    owner_user: None,
                    kind,
                },
                &sealed,
            )
            .await?;
        self.cache.evict_credential(id).await;
        Ok(version)
    }
}

fn validate(
    kind: CredentialKind,
    payload_json: &[u8],
    scope: &ConfigScope,
    owner_user: Option<UserId>,
) -> Result<(), CredentialServiceError> {
    let payload = parse_payload(kind, payload_json).map_err(CredentialServiceError::Validation)?;
    validate_scope(&payload, scope, owner_user).map_err(CredentialServiceError::Validation)
}

/// How long before expiry a provider access token is renewed.
pub const OAUTH_REFRESH_WINDOW: Duration = Duration::from_secs(300);

/// How long an access token of `lifetime` is kept: until the refresh window opens, or half its
/// life when it is shorter than two windows.
pub fn oauth_token_ttl(lifetime: Duration) -> Duration {
    if lifetime > OAUTH_REFRESH_WINDOW * 2 {
        lifetime - OAUTH_REFRESH_WINDOW
    } else {
        lifetime / 2
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum OauthTokenError {
    /// No token of this credential version is stored; the refresh job fills it in.
    #[error("no access token is stored for the credential")]
    NotStored,
    #[error(transparent)]
    Store(#[from] OauthTokenStoreError),
    #[error("access token encryption failed: {0}")]
    Envelope(#[from] EnvelopeError),
    #[error("the stored access token is not text")]
    Corrupt,
}

/// Access tokens of `oauth_device` credentials in the token store, sealed under the data key of
/// the credential that owns them and bound to its id and version.
pub struct OauthTokenVault<S: OauthTokenStore, E: Envelope> {
    store: S,
    envelope: E,
}

impl<S: OauthTokenStore, E: Envelope> OauthTokenVault<S, E> {
    pub fn new(store: S, envelope: E) -> Self {
        Self { store, envelope }
    }

    fn aad(id: CredentialId, version: u64) -> Vec<u8> {
        format!("oauth_token:{id}:{version}").into_bytes()
    }

    pub async fn put(
        &self,
        id: CredentialId,
        version: u64,
        owner_key: &SealedRecord,
        token: &SecretValue,
        ttl: Duration,
    ) -> Result<(), OauthTokenError> {
        let dek = self
            .envelope
            .unwrap_data_key(&owner_key.kek_id, &owner_key.wrapped_dek)?;
        let sealed = self.envelope.seal_with_data_key(
            &dek,
            &Self::aad(id, version),
            token.expose().as_bytes(),
        )?;
        Ok(self.store.put(id, version, &sealed, ttl).await?)
    }

    /// The stored token of `row`, never fetched from the provider on this path.
    pub async fn load(&self, row: &CredentialRow) -> Result<SecretValue, OauthTokenError> {
        let stored = self
            .store
            .get(row.id, row.version)
            .await?
            .ok_or(OauthTokenError::NotStored)?;
        let dek = self
            .envelope
            .unwrap_data_key(&row.sealed.kek_id, &row.sealed.wrapped_dek)?;
        let opened = self.envelope.open_with_data_key(
            &dek,
            &Self::aad(row.id, row.version),
            &stored.sealed,
        )?;
        String::from_utf8(opened.to_vec())
            .map(SecretValue::new)
            .map_err(|_| OauthTokenError::Corrupt)
    }

    /// Whether the refresh job must fetch a token for `row` now: none is stored or the stored
    /// one has less than `window` left.
    pub async fn due(
        &self,
        row: &CredentialRow,
        window: Duration,
    ) -> Result<bool, OauthTokenError> {
        let stored = self.store.get(row.id, row.version).await?;
        Ok(stored.is_none_or(|token| token.ttl_left <= window))
    }

    pub async fn remove(&self, id: CredentialId, version: u64) -> Result<(), OauthTokenError> {
        Ok(self.store.delete(id, version).await?)
    }
}
