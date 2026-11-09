//! The providers the gateway serves with and the plaintext credentials of a call (plan Task 26,
//! design §7.3, §8.13). Part A registers the adapters of the built-in OpenAI-compatible specs;
//! the native adapters (ollama, Task 32) and the endpoint family adapters of P4 (OpenAI and Azure
//! OpenAI, Gemini, Anthropic skills; Task 27) are added to [`build`].

use std::collections::BTreeMap;
use std::sync::Arc;

use futures_util::future::BoxFuture;
use http::HeaderName;
use litellm_app::config::SnapshotHandle;
use litellm_app::error::AppError;
use litellm_app::inference::CredentialResolver;
use litellm_app::secrets::CredentialService;
use litellm_domain::credential::CredentialPayload;
use litellm_domain::ids::{CredentialId, OrgId};
use litellm_domain::secret_ref::SecretField;
use litellm_infra_postgres::credentials::PgCredentialRepo;
use litellm_infra_providers_anthropic::{ANTHROPIC, AnthropicDeps, SkillsAdapter};
use litellm_infra_providers_compat::adapter::{CompatAdapter, CompatDeps, UnregisteredQuirk};
use litellm_infra_providers_compat::validate::SpecSet;
use litellm_infra_providers_google::{GEMINI, GoogleAdapter, GoogleDeps};
use litellm_infra_providers_native::ollama::{self, OllamaAdapter, OllamaDeps};
use litellm_infra_providers_openai::{AZURE, Flavor, OPENAI, OpenAiAdapter, OpenAiDeps};
use litellm_infra_secrets::{KeyRing, Resolver};
use litellm_ports::config::{CredentialRow, DeploymentRow};
use litellm_ports::passthrough::{CredentialRefusal, PassthroughCredentials};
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

/// Providers whose adapter is not built from a spec, with the credential format each one takes:
/// the ids the registry and the credential resolver both serve.
const NATIVE_PROVIDERS: [&str; 5] = [ollama::PROVIDER_ID, OPENAI, AZURE, GEMINI, ANTHROPIC];

/// What the native and family adapters are built from.
pub(crate) struct NativeDeps {
    pub(crate) ollama: OllamaDeps,
    pub(crate) openai: OpenAiDeps,
    pub(crate) google: GoogleDeps,
    pub(crate) anthropic: AnthropicDeps,
}

/// The registry of the providers calls are routed to, and the adapters that format their
/// credentials.
pub(crate) struct Providers {
    pub(crate) registry: Arc<ProviderRegistry>,
    adapters: BTreeMap<String, CompatAdapter>,
    ollama: OllamaAdapter,
}

/// One adapter per built-in spec and the native adapters. The adapter that serves calls is
/// consumed by its ports, so the one that formats credentials is a second instance.
pub(crate) fn build(
    specs: &SpecSet,
    deps: &CompatDeps,
    native: NativeDeps,
) -> Result<Providers, ProvidersError> {
    let NativeDeps {
        ollama,
        openai,
        google,
        anthropic,
    } = native;
    let mut ports = vec![
        OllamaAdapter::new(ollama.clone()).ports(),
        OpenAiAdapter::new(Flavor::OpenAi, openai.clone()).ports(),
        OpenAiAdapter::new(Flavor::Azure, openai).ports(),
        GoogleAdapter::new(google).ports(),
        SkillsAdapter::new(anthropic).ports(),
    ];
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
        ollama: OllamaAdapter::new(ollama),
    })
}

/// `key` as the native adapter of `provider` sends it; `None` for a provider that has none.
fn native_credentials(provider: &str, key: &SecretValue) -> Option<ResolvedCredentials> {
    let (name, value) = match provider {
        OPENAI => (
            "authorization",
            SecretValue::new(format!("Bearer {}", key.expose())),
        ),
        AZURE => ("api-key", key.clone()),
        GEMINI => ("x-goog-api-key", key.clone()),
        ANTHROPIC => ("x-api-key", key.clone()),
        _ => return None,
    };
    Some(ResolvedCredentials::Header {
        name: HeaderName::from_static(name),
        value,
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
            ollama: self.ollama,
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
    ollama: OllamaAdapter,
}

impl ProductionCredentials {
    /// How many providers this resolver formats credentials for.
    pub(crate) fn provider_count(&self) -> usize {
        self.adapters.len().saturating_add(NATIVE_PROVIDERS.len())
    }

    /// `key` as the provider's adapter sends it.
    fn format(&self, provider: &str, key: &SecretValue) -> Result<ResolvedCredentials, AppError> {
        let formatted = if let Some(native) = native_credentials(provider, key) {
            Some(native)
        } else if provider == ollama::PROVIDER_ID {
            self.ollama.credentials_for(key)
        } else {
            self.adapters
                .get(provider)
                .ok_or(AppError::Internal("no adapter serves the provider"))?
                .credentials_for(None, key)
        };
        formatted.ok_or(AppError::Internal(
            "the provider's credential format is invalid",
        ))
    }

    fn serves(&self, provider: &str) -> bool {
        NATIVE_PROVIDERS.contains(&provider) || self.adapters.contains_key(provider)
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
        if !self.serves(&deployment.provider) {
            return Err(AppError::Internal("no adapter serves the provider"));
        }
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
        self.format(&deployment.provider, &key)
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

impl PassthroughCredentials for ProductionCredentials {
    /// The key of `credential` as the provider the credential is restricted to sends it, else as
    /// a bearer token. A credential is found only among those of `owner` (the gateway-wide ones
    /// for `None`), never among another owner's or a user's own.
    fn resolve<'a>(
        &'a self,
        owner: Option<OrgId>,
        credential: CredentialId,
        origin: &'a str,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, CredentialRefusal>> {
        Box::pin(async move {
            let row = {
                let snapshot = self.snapshot.load();
                let rows = match owner {
                    None => &snapshot.global.credentials,
                    Some(org) => {
                        &snapshot
                            .orgs
                            .get(&org)
                            .ok_or(CredentialRefusal::NotOwned)?
                            .credentials
                    }
                };
                rows.iter()
                    .find(|row| row.id == credential && row.owner_user_id.is_none())
                    .cloned()
                    .ok_or(CredentialRefusal::NotOwned)?
            };
            if !row.allowed_origins.is_empty() && !row.allowed_origins.iter().any(|o| o == origin) {
                return Err(CredentialRefusal::OriginNotAllowed);
            }
            let key = self
                .key_of(&row)
                .await
                .map_err(|_| CredentialRefusal::Unusable)?;
            match row
                .allowed_provider
                .as_deref()
                .filter(|provider| self.serves(provider))
            {
                Some(provider) => self
                    .format(provider, &key)
                    .map_err(|_| CredentialRefusal::Unusable),
                None => Ok(ResolvedCredentials::Header {
                    name: HeaderName::from_static("authorization"),
                    value: SecretValue::new(format!("Bearer {}", key.expose())),
                }),
            }
        })
    }
}
