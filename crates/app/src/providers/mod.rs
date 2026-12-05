//! The plaintext credentials of a call (plan P5 Task 8, design §7.2, §8.13): which source a
//! deployment's credentials come from, decided without naming any provider. A client key and a
//! stored api key are formatted by the adapter the registry holds (an adapter that takes no stored
//! api key, such as Vertex AI, refuses one before it is opened), any other stored kind by the
//! `TokenSource` registered for it, and a gateway-wide deployment with neither falls back to the
//! adapter's host identity. No value reaches a log.

use std::collections::BTreeMap;
use std::sync::Arc;

use futures_util::future::BoxFuture;
use litellm_domain::credential::{CredentialKind, CredentialPayload};
use litellm_domain::ids::{CredentialId, UserId};
use litellm_domain::secret_ref::SecretField;
use litellm_ports::config::{CredentialRow, DeploymentRow};
use litellm_ports::provider::{
    CallerCredential, Provider, ProviderId, ProviderRegistry, ResolvedCredentials, TokenSource,
};
use litellm_util::secret::SecretValue;

pub mod aliases;
pub mod attestation;

use crate::error::AppError;
use crate::inference::CredentialResolver;

const NO_ADAPTER: AppError = AppError::Internal("no adapter serves the provider");
const NO_CREDENTIAL_ROW: AppError =
    AppError::Internal("the deployment's credential is not in the configuration");
const INVALID_FORMAT: AppError = AppError::Internal("the provider's credential format is invalid");
const KIND_REFUSED: AppError =
    AppError::Internal("the credential kind is not served by this provider");
const NO_OWN_CREDENTIAL: AppError =
    AppError::Internal("an organization's deployment has no credential of its own");
const NO_CALLER_SOURCE: AppError =
    AppError::Internal("no source of callers' own tokens is configured");
const CALLER_PROVIDER_MISMATCH: AppError =
    AppError::Internal("the deployment's credential is not a personal credential of its provider");

/// Where stored credentials are read from and opened.
pub trait CredentialStore: Send + Sync {
    /// The credential `id` among the deployment owner's: the gateway-wide ones for a gateway-wide
    /// deployment, the owning organization's for an organization's.
    fn row(&self, d: &DeploymentRow, id: CredentialId) -> Option<CredentialRow>;

    fn open<'a>(
        &'a self,
        row: &'a CredentialRow,
    ) -> BoxFuture<'a, Result<CredentialPayload, AppError>>;

    /// The value of a payload field of `row`.
    fn secret<'a>(
        &'a self,
        row: &'a CredentialRow,
        field: SecretField,
    ) -> BoxFuture<'a, Result<SecretValue, AppError>>;
}

/// `TokenSource`s by the stored credential kind they serve.
pub type TokenSources = BTreeMap<CredentialKind, Arc<dyn TokenSource>>;

/// The calling user's own token for an adapter whose calls carry it (design §7.3.5, user ruling 28
/// of 2026-12-04): the user's personal connection to `row` (the deployment's `per_user_oauth`
/// credential), or the user's delegated OAuth token for the MCP server the deployment names. A
/// missing token refuses the call; nothing else is tried.
pub trait CallerTokens: Send + Sync {
    fn token<'a>(
        &'a self,
        kind: CallerCredential,
        user: UserId,
        d: &'a DeploymentRow,
        row: Option<&'a CredentialRow>,
    ) -> BoxFuture<'a, Result<SecretValue, AppError>>;
}

pub struct ProviderCredentials {
    registry: Arc<ProviderRegistry>,
    store: Arc<dyn CredentialStore>,
    sources: TokenSources,
    callers: Option<Arc<dyn CallerTokens>>,
}

impl ProviderCredentials {
    pub fn new(
        registry: Arc<ProviderRegistry>,
        store: Arc<dyn CredentialStore>,
        sources: TokenSources,
    ) -> Self {
        Self {
            registry,
            store,
            sources,
            callers: None,
        }
    }

    /// Serves the adapters whose calls carry the calling user's own token from `callers`; without
    /// it every such call is refused.
    pub fn with_callers(mut self, callers: Arc<dyn CallerTokens>) -> Self {
        self.callers = Some(callers);
        self
    }

    /// How many providers credentials can be formatted for.
    pub fn provider_count(&self) -> usize {
        self.registry.ids().count()
    }

    pub fn serves(&self, provider: &str) -> bool {
        self.provider(provider).is_some()
    }

    fn provider(&self, id: &str) -> Option<&dyn Provider> {
        self.registry
            .get(&ProviderId(id.to_owned()))
            .map(|ports| ports.provider())
    }

    /// A stored api `key` as the provider's adapter sends it. An adapter that takes no stored api
    /// key refuses it.
    pub fn format(
        &self,
        provider: &str,
        key: &SecretValue,
    ) -> Result<ResolvedCredentials, AppError> {
        let adapter = self.provider(provider).ok_or(NO_ADAPTER)?;
        if !adapter.takes_stored_api_key() {
            tracing::error!(
                provider,
                "the provider takes no stored api key; configure a credential kind it serves"
            );
            return Err(KIND_REFUSED);
        }
        adapter.credentials_for(key).ok_or(INVALID_FORMAT)
    }

    /// The api key a stored credential holds.
    pub async fn api_key(
        &self,
        row: &CredentialRow,
        payload: CredentialPayload,
    ) -> Result<SecretValue, AppError> {
        let (CredentialPayload::ApiKey(api_key) | CredentialPayload::AzureApiKey(api_key)) =
            payload
        else {
            tracing::error!(credential = %row.id, kind = row.kind.name(), "the credential kind is not served by this provider");
            return Err(KIND_REFUSED);
        };
        self.store.secret(row, api_key.api_key).await
    }

    pub async fn open(&self, row: &CredentialRow) -> Result<CredentialPayload, AppError> {
        self.store.open(row).await
    }

    async fn resolve_call(
        &self,
        d: &DeploymentRow,
        request_key: Option<&SecretValue>,
        user: Option<UserId>,
    ) -> Result<ResolvedCredentials, AppError> {
        let provider = self.provider(&d.provider).ok_or(NO_ADAPTER)?;
        let caller = provider.caller_credential();
        if caller != CallerCredential::Deployment {
            return self
                .caller_call(provider, caller, d, request_key, user)
                .await;
        }
        if let Some(key) = request_key {
            return provider.credentials_for(key).ok_or(INVALID_FORMAT);
        }
        let Some(id) = d.credential_id else {
            return Self::without_credential(provider, d).await;
        };
        let row = self.store.row(d, id).ok_or(NO_CREDENTIAL_ROW)?;
        if let Some(source) = self.sources.get(&row.kind) {
            return source.resolve(&row, d).await.map_err(|error| {
                tracing::error!(credential = %row.id, %error, "a credential source failed");
                AppError::Internal(error.0)
            });
        }
        if !provider.takes_stored_api_key() {
            tracing::error!(
                credential = %row.id,
                kind = row.kind.name(),
                provider = %d.provider,
                "the provider takes no stored api key; configure a credential kind it serves"
            );
            return Err(KIND_REFUSED);
        }
        let payload = self.store.open(&row).await?;
        let key = self.api_key(&row, payload).await?;
        provider.credentials_for(&key).ok_or(INVALID_FORMAT)
    }

    /// A call that carries its user's own token: refused for a client key (the caller's identity
    /// is the principal's, never one the request supplies), for a principal that is not a user and
    /// for a deployment whose credential is not a personal credential of the same provider.
    async fn caller_call(
        &self,
        provider: &dyn Provider,
        kind: CallerCredential,
        d: &DeploymentRow,
        request_key: Option<&SecretValue>,
        user: Option<UserId>,
    ) -> Result<ResolvedCredentials, AppError> {
        if request_key.is_some() {
            tracing::warn!(provider = %d.provider, "a client key is refused for a provider that takes the caller's own token");
            return Err(AppError::InvalidRequest {
                reason: format!(
                    "{} takes no client key; connect your own account",
                    d.provider
                ),
            });
        }
        let Some(user) = user else {
            tracing::warn!(provider = %d.provider, "a caller that is not a user has no token of its own for the provider");
            return Err(AppError::InvalidRequest {
                reason: format!("{} is served only for a user's own account", d.provider),
            });
        };
        let callers = self.callers.as_ref().ok_or(NO_CALLER_SOURCE)?;
        let row = match kind {
            CallerCredential::PersonalConnection => {
                let id = d.credential_id.ok_or(CALLER_PROVIDER_MISMATCH)?;
                let row = self.store.row(d, id).ok_or(NO_CREDENTIAL_ROW)?;
                if row.kind != CredentialKind::OauthDevice
                    || row.owner_user_id.is_some()
                    || row.allowed_provider.as_deref() != Some(d.provider.as_str())
                {
                    tracing::error!(credential = %row.id, provider = %d.provider, "the deployment's credential is not a personal credential of its provider");
                    return Err(CALLER_PROVIDER_MISMATCH);
                }
                Some(row)
            }
            CallerCredential::DelegatedOauth | CallerCredential::Deployment => None,
        };
        let token = callers.token(kind, user, d, row.as_ref()).await?;
        provider.credentials_for(&token).ok_or(INVALID_FORMAT)
    }

    /// A deployment with no client key and no stored credential: only a gateway-wide one may use
    /// the adapter's host identity. An organization's deployment never borrows it, and an adapter
    /// that has one makes the missing credential an error.
    async fn without_credential(
        provider: &dyn Provider,
        d: &DeploymentRow,
    ) -> Result<ResolvedCredentials, AppError> {
        if d.owner_org.is_none() {
            let Some(host) = provider.host_credentials(d) else {
                return Ok(ResolvedCredentials::None);
            };
            return host.await.map_err(|error| AppError::Internal(error.0));
        }
        if provider.host_credentials(d).is_some() {
            tracing::error!("an organization's deployment has no credential of its own");
            return Err(NO_OWN_CREDENTIAL);
        }
        Ok(ResolvedCredentials::None)
    }
}

impl CredentialResolver for ProviderCredentials {
    fn resolve<'a>(
        &'a self,
        deployment: &'a DeploymentRow,
        request_key: Option<&'a SecretValue>,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, AppError>> {
        Box::pin(self.resolve_call(deployment, request_key, None))
    }

    fn resolve_for<'a>(
        &'a self,
        deployment: &'a DeploymentRow,
        request_key: Option<&'a SecretValue>,
        user: Option<UserId>,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, AppError>> {
        Box::pin(self.resolve_call(deployment, request_key, user))
    }
}
