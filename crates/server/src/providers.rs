//! The providers the gateway serves with and the plaintext credentials of a call (plan Task 26,
//! design §7.3, §8.13). Part A registers the adapters of the built-in OpenAI-compatible specs;
//! the native adapters of Part B are added to [`build`] as their tasks land.

use std::collections::BTreeMap;
use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_app::config::SnapshotHandle;
use litellm_app::error::AppError;
use litellm_app::inference::CredentialResolver;
use litellm_app::secrets::CredentialService;
use litellm_domain::credential::CredentialPayload;
use litellm_domain::ids::CredentialId;
use litellm_domain::secret_ref::SecretField;
use litellm_infra_postgres::credentials::PgCredentialRepo;
use litellm_infra_providers_compat::adapter::{CompatAdapter, CompatDeps, UnregisteredQuirk};
use litellm_infra_providers_compat::validate::SpecSet;
use litellm_infra_secrets::{KeyRing, Resolver};
use litellm_ports::config::{CredentialRow, DeploymentRow};
use litellm_ports::provider::{ProviderRegistry, RegistryError, ResolvedCredentials};
use litellm_ports::secrets::SecretResolver;
use litellm_util::secret::SecretValue;

/// Why the provider registry cannot be assembled.
#[derive(Debug, thiserror::Error)]
pub(crate) enum ProvidersError {
    #[error(transparent)]
    Quirk(#[from] UnregisteredQuirk),
    #[error(transparent)]
    Registry(#[from] RegistryError),
}

/// The registry of the providers calls are routed to, and the adapters that format their
/// credentials.
pub(crate) struct Providers {
    pub(crate) registry: Arc<ProviderRegistry>,
    adapters: BTreeMap<String, CompatAdapter>,
}

/// One adapter per built-in spec. The adapter that serves calls is consumed by its ports, so the
/// one that formats credentials is a second instance of the same spec.
pub(crate) fn build(specs: &SpecSet, deps: &CompatDeps) -> Result<Providers, ProvidersError> {
    let mut ports = Vec::new();
    let mut adapters = BTreeMap::new();
    for spec in specs.iter() {
        ports.push(CompatAdapter::new(deps.clone(), Arc::clone(spec))?.ports());
        adapters.insert(
            spec.spec().id.clone(),
            CompatAdapter::new(deps.clone(), Arc::clone(spec))?,
        );
    }
    Ok(Providers {
        registry: Arc::new(ProviderRegistry::new(ports)?),
        adapters,
    })
}

impl Providers {
    /// The credential resolver over these adapters, reading credentials from `snapshot`.
    pub(crate) fn credentials(
        self,
        snapshot: SnapshotHandle,
        service: Arc<CredentialService<PgCredentialRepo, Arc<KeyRing>>>,
        secrets: Arc<Resolver>,
    ) -> ProductionCredentials {
        ProductionCredentials {
            snapshot,
            service,
            secrets,
            adapters: self.adapters,
        }
    }
}

/// Resolves the credentials of a call from the configuration snapshot: the deployment's stored
/// credential (opened through the credential service, whose plaintext cache is keyed by version),
/// or the client's own key of a BYOK request. No value reaches a log.
pub(crate) struct ProductionCredentials {
    snapshot: SnapshotHandle,
    service: Arc<CredentialService<PgCredentialRepo, Arc<KeyRing>>>,
    secrets: Arc<Resolver>,
    adapters: BTreeMap<String, CompatAdapter>,
}

impl ProductionCredentials {
    /// How many providers this resolver formats credentials for.
    pub(crate) fn provider_count(&self) -> usize {
        self.adapters.len()
    }

    fn row(&self, deployment: &DeploymentRow, id: CredentialId) -> Option<CredentialRow> {
        let snapshot = self.snapshot.load();
        let rows = match deployment.owner_org {
            None => &snapshot.global.credentials,
            Some(org) => &snapshot.orgs.get(&org)?.credentials,
        };
        rows.iter().find(|row| row.id == id).cloned()
    }

    async fn key_of(&self, row: &CredentialRow) -> Result<SecretValue, AppError> {
        let payload = self.service.open(row).await.map_err(|error| {
            tracing::error!(credential = %row.id, %error, "a stored credential cannot be opened");
            AppError::Internal("a stored credential cannot be opened")
        })?;
        let CredentialPayload::ApiKey(api_key) = payload else {
            tracing::error!(credential = %row.id, kind = row.kind.name(), "the credential kind is not served by this provider");
            return Err(AppError::Internal(
                "the credential kind is not served by this provider",
            ));
        };
        match api_key.api_key {
            SecretField::Inline(value) => Ok(value),
            SecretField::Reference(reference) => {
                self.secrets.resolve(&reference).await.map_err(|error| {
                    tracing::error!(credential = %row.id, %error, "a credential reference cannot be resolved");
                    AppError::Internal("a credential reference cannot be resolved")
                })
            }
        }
    }

    async fn resolve_call(
        &self,
        deployment: &DeploymentRow,
        request_key: Option<&SecretValue>,
    ) -> Result<ResolvedCredentials, AppError> {
        let adapter = self
            .adapters
            .get(&deployment.provider)
            .ok_or(AppError::Internal("no adapter serves the provider"))?;
        let key = match (request_key, deployment.credential_id) {
            (Some(key), _) => key.clone(),
            (None, None) => return Ok(ResolvedCredentials::None),
            (None, Some(id)) => {
                let row = self.row(deployment, id).ok_or(AppError::Internal(
                    "the deployment's credential is not in the configuration",
                ))?;
                self.key_of(&row).await?
            }
        };
        adapter
            .credentials_for(None, &key)
            .ok_or(AppError::Internal(
                "the provider's credential format is invalid",
            ))
    }
}

impl CredentialResolver for ProductionCredentials {
    fn resolve<'a>(
        &'a self,
        deployment: &'a DeploymentRow,
        request_key: Option<&'a SecretValue>,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, AppError>> {
        Box::pin(self.resolve_call(deployment, request_key))
    }
}
