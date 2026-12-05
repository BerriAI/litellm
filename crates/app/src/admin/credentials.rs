//! Credentials for the management API (design §8.11.4, §8.13; plan P10 Task 16): authorization,
//! audit and metadata-only reads over the existing envelope-encryption service. A credential's
//! payload is accepted on create and update and never read back: nothing here returns, logs or
//! audits it.

use std::future::Future;
use std::sync::Arc;

use litellm_domain::authz::{Action, AdminResource};
use litellm_domain::credential::{CredentialError, CredentialKind};
use litellm_domain::ids::{CredentialId, EventId, OrgId};
use litellm_ports::admin::{CredentialAdminRepo, ListScope, ProviderDirectory};
pub use litellm_ports::admin::{CredentialMeta, DeploymentRef};
use litellm_ports::clock::IdGen;
use litellm_ports::config::ConfigScope;
use litellm_ports::credentials::{AuditedCredentialRepo, CredentialRepoError};
use litellm_ports::secrets::{Envelope, KekStore};
use litellm_ports::tenancy::{Actor, AuditEntry, TenancyRepo};
use litellm_util::secret::SecretValue;

use super::failure::AdminFailure;
use super::models::{Fields, allowed, field, list_scope, missing_write, repo_failure};
use super::scope::failure as tenancy_failure;
use super::tenancy::{Tenancy, audit_entry};
use crate::secrets::{CredentialService, CredentialServiceError};

/// A new credential. `payload` is the JSON document of its kind.
pub struct CredentialDraft {
    /// `None`: a platform credential.
    pub owner_org: Option<OrgId>,
    pub name: String,
    pub kind: CredentialKind,
    pub payload: SecretValue,
    pub allowed_provider: Option<String>,
    pub allowed_origins: Vec<String>,
}

/// The kinds a credential of the management API may have. The identity secrets (SP keypairs, OIDC
/// client secrets, private keys) belong to the identity resources, and an `oauth_device` credential
/// is only the settings of personal connections ([用户裁定 2026-12-05：ruling 47]: no platform
/// refresh token is stored), each user's token coming from their own device flow.
fn creatable(kind: CredentialKind) -> bool {
    !matches!(
        kind,
        CredentialKind::IdentitySecret
            | CredentialKind::SamlSpKeypair
            | CredentialKind::OauthPrivateKey
            | CredentialKind::OauthDevice
    )
}

fn service_failure(error: CredentialServiceError) -> AdminFailure {
    match error {
        CredentialServiceError::Validation(
            e @ (CredentialError::OriginsRequired | CredentialError::InvalidOrigin),
        ) => field("allowed_origins", &e.to_string()),
        CredentialServiceError::Validation(e) | CredentialServiceError::Payload(e) => {
            field("payload", &e.to_string())
        }
        CredentialServiceError::Repo(CredentialRepoError::DuplicateName) => field(
            "name",
            "a credential with this name already exists for the owner",
        ),
        CredentialServiceError::Repo(CredentialRepoError::VersionConflict) => {
            AdminFailure::VersionConflict
        }
        CredentialServiceError::Repo(CredentialRepoError::StaleKek) => AdminFailure::KekRotating,
        other @ (CredentialServiceError::Envelope(_)
        | CredentialServiceError::Repo(CredentialRepoError::Db(_))) => {
            tracing::error!(error = %other, "a credential write failed");
            AdminFailure::Persistence
        }
    }
}

/// Credential management.
pub struct CredentialsAdmin<A, CR: AuditedCredentialRepo, E: Envelope, K, TR: TenancyRepo, G: IdGen>
{
    repo: A,
    service: Arc<CredentialService<CR, E>>,
    kek: K,
    tenancy: Tenancy<TR, G>,
    ids: G,
    providers: Arc<dyn ProviderDirectory>,
}

impl<A, CR, E, K, TR, G> CredentialsAdmin<A, CR, E, K, TR, G>
where
    A: CredentialAdminRepo,
    CR: AuditedCredentialRepo,
    E: Envelope,
    K: KekStore,
    TR: TenancyRepo,
    G: IdGen,
{
    pub fn new(
        repo: A,
        service: Arc<CredentialService<CR, E>>,
        kek: K,
        tenancy: Tenancy<TR, G>,
        ids: G,
        providers: Arc<dyn ProviderDirectory>,
    ) -> Self {
        Self {
            repo,
            service,
            kek,
            tenancy,
            ids,
            providers,
        }
    }

    fn audit(&self, actor: &Actor) -> AuditEntry {
        audit_entry(actor, EventId::new(self.ids.ulid()))
    }

    async fn active_kek(&self) -> Result<litellm_ports::secrets::KekId, AdminFailure> {
        self.kek
            .state()
            .await
            .map(|state| state.active)
            .map_err(|error| {
                tracing::error!(%error, "the key encryption key state could not be read");
                AdminFailure::Persistence
            })
    }

    /// The credential, for a caller who may read the credentials of its owner; anyone else sees
    /// no credential.
    async fn readable(
        &self,
        actor: &Actor,
        id: CredentialId,
    ) -> Result<CredentialMeta, AdminFailure> {
        let meta = self
            .repo
            .credential(id)
            .await
            .map_err(repo_failure)?
            .ok_or(AdminFailure::NotFound)?;
        if allowed(
            actor,
            Action::Read(AdminResource::Credentials),
            meta.owner_org,
        ) {
            Ok(meta)
        } else {
            Err(AdminFailure::NotFound)
        }
    }

    /// The credential, for a caller who may write the credentials of its owner; a missing or
    /// foreign credential is refused the same way (D3).
    async fn writable(
        &self,
        actor: &Actor,
        id: CredentialId,
    ) -> Result<CredentialMeta, AdminFailure> {
        let meta = self
            .repo
            .credential(id)
            .await
            .map_err(repo_failure)?
            .ok_or_else(|| missing_write(actor, AdminResource::Credentials))?;
        if allowed(
            actor,
            Action::Write(AdminResource::Credentials),
            meta.owner_org,
        ) {
            Ok(meta)
        } else {
            Err(AdminFailure::Forbidden)
        }
    }

    pub async fn get(
        &self,
        actor: &Actor,
        id: CredentialId,
    ) -> Result<CredentialMeta, AdminFailure> {
        self.readable(actor, id).await
    }

    pub async fn list(
        &self,
        actor: &Actor,
        after: Option<CredentialId>,
        limit: u32,
    ) -> Result<Vec<CredentialMeta>, AdminFailure> {
        let Some(scope) = list_scope(actor, AdminResource::Credentials) else {
            return Ok(Vec::new());
        };
        self.repo
            .credentials(&scope, after, limit)
            .await
            .map_err(repo_failure)
    }

    pub async fn create(
        &self,
        actor: &Actor,
        draft: CredentialDraft,
    ) -> Result<CredentialMeta, AdminFailure> {
        if !allowed(
            actor,
            Action::Write(AdminResource::Credentials),
            draft.owner_org,
        ) {
            return Err(AdminFailure::Forbidden);
        }
        let mut fields = Fields::default();
        if !creatable(draft.kind) {
            fields.fail("kind", "this kind of credential is not created here");
        }
        if draft.name.trim().is_empty() {
            fields.fail("name", "the name is empty");
        }
        let provider = match draft.allowed_provider.as_deref() {
            None => None,
            Some(name) => {
                let canonical = self.providers.canonical(name);
                if canonical.is_none() {
                    fields.fail("allowed_provider", "no adapter answers to this provider");
                }
                canonical
            }
        };
        fields.finish()?;
        let scope = draft
            .owner_org
            .map_or(ConfigScope::Global, ConfigScope::Org);
        let kek = self.active_kek().await?;
        let id = self
            .service
            .create_audited(
                &self.audit(actor),
                scope,
                &draft.name,
                draft.kind,
                draft.payload.expose().as_bytes(),
                provider,
                draft.allowed_origins,
                &kek,
            )
            .await
            .map_err(service_failure)?;
        self.repo
            .credential(id)
            .await
            .map_err(repo_failure)?
            .ok_or(AdminFailure::Persistence)
    }

    /// Replaces the payload of a credential; returns the new version and nothing else.
    pub async fn update_payload(
        &self,
        actor: &Actor,
        id: CredentialId,
        expected_version: u64,
        payload: SecretValue,
    ) -> Result<u64, AdminFailure> {
        let meta = self.writable(actor, id).await?;
        if meta.version != expected_version {
            return Err(AdminFailure::VersionConflict);
        }
        let scope = meta.owner_org.map_or(ConfigScope::Global, ConfigScope::Org);
        let kek = self.active_kek().await?;
        self.service
            .update_payload_audited(
                &self.audit(actor),
                id,
                expected_version,
                meta.kind,
                scope,
                payload.expose().as_bytes(),
                &kek,
            )
            .await
            .map_err(service_failure)
    }

    pub async fn rename(
        &self,
        actor: &Actor,
        id: CredentialId,
        expected_version: u64,
        name: &str,
    ) -> Result<u64, AdminFailure> {
        let meta = self.writable(actor, id).await?;
        if meta.version != expected_version {
            return Err(AdminFailure::VersionConflict);
        }
        if name.trim().is_empty() {
            return Err(field("name", "the name is empty"));
        }
        self.repo
            .rename(&self.audit(actor), id, expected_version, name)
            .await
            .map_err(repo_failure)
    }

    /// Deletes a credential no deployment uses.
    pub async fn delete(&self, actor: &Actor, id: CredentialId) -> Result<(), AdminFailure> {
        self.writable(actor, id).await?;
        self.tenancy
            .delete_credential(actor, id)
            .await
            .map(|_| ())
            .map_err(tenancy_failure)
    }

    /// The live deployments that use the credential, of the organizations the caller reads.
    pub async fn usage(
        &self,
        actor: &Actor,
        id: CredentialId,
    ) -> Result<Vec<DeploymentRef>, AdminFailure> {
        self.readable(actor, id).await?;
        let scope = match list_scope(actor, AdminResource::Deployments) {
            Some(scope) => scope,
            None => ListScope::Orgs(Vec::new()),
        };
        self.repo.usage(id, &scope).await.map_err(repo_failure)
    }
}

/// What the HTTP layer needs from credential management.
pub trait CredentialsFlows: Send + Sync + 'static {
    fn get(
        &self,
        actor: &Actor,
        id: CredentialId,
    ) -> impl Future<Output = Result<CredentialMeta, AdminFailure>> + Send;
    fn list(
        &self,
        actor: &Actor,
        after: Option<CredentialId>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<CredentialMeta>, AdminFailure>> + Send;
    fn create(
        &self,
        actor: &Actor,
        draft: CredentialDraft,
    ) -> impl Future<Output = Result<CredentialMeta, AdminFailure>> + Send;
    fn update_payload(
        &self,
        actor: &Actor,
        id: CredentialId,
        expected_version: u64,
        payload: SecretValue,
    ) -> impl Future<Output = Result<u64, AdminFailure>> + Send;
    fn rename(
        &self,
        actor: &Actor,
        id: CredentialId,
        expected_version: u64,
        name: &str,
    ) -> impl Future<Output = Result<u64, AdminFailure>> + Send;
    fn delete(
        &self,
        actor: &Actor,
        id: CredentialId,
    ) -> impl Future<Output = Result<(), AdminFailure>> + Send;
    fn usage(
        &self,
        actor: &Actor,
        id: CredentialId,
    ) -> impl Future<Output = Result<Vec<DeploymentRef>, AdminFailure>> + Send;
}

impl<A, CR, E, K, TR, G> CredentialsFlows for CredentialsAdmin<A, CR, E, K, TR, G>
where
    A: CredentialAdminRepo + 'static,
    CR: AuditedCredentialRepo + 'static,
    E: Envelope + 'static,
    K: KekStore + 'static,
    TR: TenancyRepo + 'static,
    G: IdGen + 'static,
{
    async fn get(&self, actor: &Actor, id: CredentialId) -> Result<CredentialMeta, AdminFailure> {
        CredentialsAdmin::get(self, actor, id).await
    }

    async fn list(
        &self,
        actor: &Actor,
        after: Option<CredentialId>,
        limit: u32,
    ) -> Result<Vec<CredentialMeta>, AdminFailure> {
        CredentialsAdmin::list(self, actor, after, limit).await
    }

    async fn create(
        &self,
        actor: &Actor,
        draft: CredentialDraft,
    ) -> Result<CredentialMeta, AdminFailure> {
        CredentialsAdmin::create(self, actor, draft).await
    }

    async fn update_payload(
        &self,
        actor: &Actor,
        id: CredentialId,
        expected_version: u64,
        payload: SecretValue,
    ) -> Result<u64, AdminFailure> {
        CredentialsAdmin::update_payload(self, actor, id, expected_version, payload).await
    }

    async fn rename(
        &self,
        actor: &Actor,
        id: CredentialId,
        expected_version: u64,
        name: &str,
    ) -> Result<u64, AdminFailure> {
        CredentialsAdmin::rename(self, actor, id, expected_version, name).await
    }

    async fn delete(&self, actor: &Actor, id: CredentialId) -> Result<(), AdminFailure> {
        CredentialsAdmin::delete(self, actor, id).await
    }

    async fn usage(
        &self,
        actor: &Actor,
        id: CredentialId,
    ) -> Result<Vec<DeploymentRef>, AdminFailure> {
        CredentialsAdmin::usage(self, actor, id).await
    }
}
