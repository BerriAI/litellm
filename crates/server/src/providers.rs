//! The providers the gateway serves with and the plaintext credentials of a call (plan Task 26,
//! design §7.3, §8.13). Part A registers the adapters of the built-in OpenAI-compatible specs;
//! the native adapters of Part B are added to [`build`] as their tasks land (ollama, Task 32).

use std::collections::{BTreeMap, BTreeSet};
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
use litellm_infra_providers_anthropic::{
    AnthropicAdapter, AnthropicDeps, BetaPolicy, PROVIDER_ID as ANTHROPIC_ID,
};
use litellm_infra_providers_compat::adapter::{CompatAdapter, CompatDeps, UnregisteredQuirk};
use litellm_infra_providers_compat::validate::SpecSet;
use litellm_infra_providers_native::ollama::{self, OllamaAdapter, OllamaDeps};
use litellm_infra_providers_openai::{AZURE_ID, AzureOpenAiAdapter, BuildError, OPENAI_ID, OpenAiAdapter};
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
    #[error(transparent)]
    OpenAi(#[from] BuildError),
}

/// The registry of the providers calls are routed to, and the adapters that format their
/// credentials.
pub(crate) struct Providers {
    pub(crate) registry: Arc<ProviderRegistry>,
    adapters: BTreeMap<String, CompatAdapter>,
    ollama: OllamaAdapter,
    anthropic: AnthropicAdapter,
    openai: OpenAiAdapter,
    azure: AzureOpenAiAdapter,
}

fn anthropic_deps(deps: &CompatDeps, betas: &BTreeSet<String>) -> AnthropicDeps {
    AnthropicDeps {
        http: deps.http.clone(),
        global_policy: deps.global_policy.clone(),
        prices: Arc::clone(&deps.prices),
        clock: Arc::clone(&deps.clock),
        betas: BetaPolicy::new(betas.iter().cloned()),
        estimate_margin_permille: deps.estimate_margin_permille,
    }
}

/// One adapter per built-in spec and the native adapters. The adapter that serves calls is
/// consumed by its ports, so the one that formats credentials is a second instance.
pub(crate) fn build(
    specs: &SpecSet,
    deps: &CompatDeps,
    ollama: OllamaDeps,
    anthropic_betas: BTreeSet<String>,
) -> Result<Providers, ProvidersError> {
    let mut ports = vec![
        OllamaAdapter::new(ollama.clone()).ports(),
        AnthropicAdapter::new(anthropic_deps(deps, &anthropic_betas)).ports(),
        OpenAiAdapter::openai(deps)?.ports(),
        AzureOpenAiAdapter::azure(deps)?.ports(),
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
        anthropic: AnthropicAdapter::new(anthropic_deps(deps, &anthropic_betas)),
        openai: OpenAiAdapter::openai(deps)?,
        azure: AzureOpenAiAdapter::azure(deps)?,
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
            anthropic: self.anthropic,
            openai: self.openai,
            azure: self.azure,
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
    anthropic: AnthropicAdapter,
    openai: OpenAiAdapter,
    azure: AzureOpenAiAdapter,
}

impl ProductionCredentials {
    /// How many providers this resolver formats credentials for.
    pub(crate) fn provider_count(&self) -> usize {
        self.adapters.len().saturating_add(4)
    }

    /// `key` as the provider's adapter sends it.
    fn format(&self, provider: &str, key: &SecretValue) -> Result<ResolvedCredentials, AppError> {
        let formatted = if provider == ollama::PROVIDER_ID {
            self.ollama.credentials_for(key)
        } else if provider == ANTHROPIC_ID {
            self.anthropic.credentials_for(key)
        } else if provider == OPENAI_ID {
            self.openai.credentials_for(key)
        } else if provider == AZURE_ID {
            self.azure.credentials_for(key)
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
        provider == ollama::PROVIDER_ID
            || provider == ANTHROPIC_ID
            || provider == OPENAI_ID
            || provider == AZURE_ID
            || self.adapters.contains_key(provider)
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
        let (CredentialPayload::ApiKey(api_key) | CredentialPayload::AzureApiKey(api_key)) = payload else {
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
