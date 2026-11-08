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
use litellm_domain::credential::{AwsPayload, AzureClientSecretPayload, CredentialPayload};
use litellm_domain::ids::CredentialId;
use litellm_domain::secret_ref::SecretField;
use litellm_infra_cloud_auth::CloudIdentities;
use litellm_infra_cloud_auth::aws::AwsAuthConfig;
use litellm_infra_postgres::credentials::PgCredentialRepo;
use litellm_infra_providers_anthropic::{
    AnthropicAdapter, AnthropicDeps, BetaPolicy, PROVIDER_ID as ANTHROPIC_ID,
};
use litellm_infra_providers_aws::{BedrockAdapter, BedrockDeps, PROVIDER_ID as BEDROCK_ID};
use litellm_infra_providers_azure_ai::{AzureAiAdapter, PROVIDER_ID as AZURE_AI_ID};
use litellm_infra_providers_compat::adapter::{CompatAdapter, CompatDeps, UnregisteredQuirk};
use litellm_infra_providers_compat::validate::SpecSet;
use litellm_infra_providers_google::GoogleDeps;
use litellm_infra_providers_google::gemini::{self, GeminiAdapter};
use litellm_infra_providers_google::vertex::{self, VertexAdapter};
use litellm_infra_providers_native::cohere::{self, CohereAdapter, CohereDeps};
use litellm_infra_providers_native::ollama::{self, OllamaAdapter, OllamaDeps};
use litellm_infra_providers_openai::{
    AZURE_ID, AzureOpenAiAdapter, BuildError, OPENAI_ID, OpenAiAdapter, azure,
};
use litellm_infra_secrets::{KeyRing, Resolver};
use litellm_ports::config::{CredentialRow, DeploymentRow};
use litellm_ports::provider::{ProviderRegistry, RegistryError, ResolvedCredentials};
use litellm_ports::secrets::SecretResolver;
use litellm_util::secret::SecretValue;

const AWS_REGION_PARAM: &str = "region";
const DEFAULT_AWS_REGION: &str = "us-east-1";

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
    gemini: GeminiAdapter,
    vertex: VertexAdapter,
    bedrock: BedrockAdapter,
    azure_ai: AzureAiAdapter,
    cohere: CohereAdapter,
}

fn cohere_deps(deps: &CompatDeps) -> CohereDeps {
    CohereDeps {
        http: deps.http.clone(),
        global_policy: deps.global_policy.clone(),
        prices: Arc::clone(&deps.prices),
        clock: Arc::clone(&deps.clock),
    }
}

fn bedrock_deps(deps: &CompatDeps, ollama: &OllamaDeps) -> BedrockDeps {
    BedrockDeps {
        http: deps.http.clone(),
        global_policy: deps.global_policy.clone(),
        prices: Arc::clone(&deps.prices),
        clock: Arc::clone(&deps.clock),
        ids: Arc::clone(&ollama.ids),
    }
}

fn google_deps(deps: &CompatDeps, ollama: &OllamaDeps) -> GoogleDeps {
    GoogleDeps {
        http: deps.http.clone(),
        global_policy: deps.global_policy.clone(),
        prices: Arc::clone(&deps.prices),
        clock: Arc::clone(&deps.clock),
        ids: Arc::clone(&ollama.ids),
        estimate_margin_permille: deps.estimate_margin_permille,
        extra_token_hosts: Vec::new(),
    }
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
    let google = google_deps(deps, &ollama);
    let bedrock = bedrock_deps(deps, &ollama);
    let mut ports = vec![
        OllamaAdapter::new(ollama.clone()).ports(),
        AnthropicAdapter::new(anthropic_deps(deps, &anthropic_betas)).ports(),
        OpenAiAdapter::openai(deps)?.ports(),
        AzureOpenAiAdapter::azure(deps)?.ports(),
        GeminiAdapter::new(google.clone()).ports(),
        VertexAdapter::new(google.clone()).ports(),
        BedrockAdapter::new(bedrock.clone()).ports(),
        AzureAiAdapter::new(deps)?.ports(),
        CohereAdapter::new(cohere_deps(deps)).ports(),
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
        gemini: GeminiAdapter::new(google.clone()),
        vertex: VertexAdapter::new(google.clone()),
        bedrock: BedrockAdapter::new(bedrock),
        azure_ai: AzureAiAdapter::new(deps)?,
        cohere: CohereAdapter::new(cohere_deps(deps)),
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
            identities: CloudIdentities::new(),
            adapters: self.adapters,
            ollama: self.ollama,
            anthropic: self.anthropic,
            openai: self.openai,
            azure: self.azure,
            gemini: self.gemini,
            vertex: self.vertex,
            bedrock: self.bedrock,
            azure_ai: self.azure_ai,
            cohere: self.cohere,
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
    identities: CloudIdentities,
    adapters: BTreeMap<String, CompatAdapter>,
    ollama: OllamaAdapter,
    anthropic: AnthropicAdapter,
    openai: OpenAiAdapter,
    azure: AzureOpenAiAdapter,
    gemini: GeminiAdapter,
    vertex: VertexAdapter,
    bedrock: BedrockAdapter,
    azure_ai: AzureAiAdapter,
    cohere: CohereAdapter,
}

impl ProductionCredentials {
    /// How many providers this resolver formats credentials for.
    pub(crate) fn provider_count(&self) -> usize {
        self.adapters.len().saturating_add(9)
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
        } else if provider == gemini::PROVIDER_ID {
            self.gemini.credentials_for(key)
        } else if provider == BEDROCK_ID {
            self.bedrock.credentials_for(key)
        } else if provider == AZURE_AI_ID {
            self.azure_ai.credentials_for(key)
        } else if provider == cohere::PROVIDER_ID {
            self.cohere.credentials_for(key)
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
            || provider == gemini::PROVIDER_ID
            || provider == vertex::PROVIDER_ID
            || provider == BEDROCK_ID
            || provider == AZURE_AI_ID
            || provider == cohere::PROVIDER_ID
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

    async fn open(&self, row: &CredentialRow) -> Result<CredentialPayload, AppError> {
        self.service.open(row).await.map_err(|error| {
            tracing::error!(credential = %row.id, %error, "a stored credential cannot be opened");
            AppError::Internal("a stored credential cannot be opened")
        })
    }

    /// The value of a payload field. An organization's credential is self-contained: a reference
    /// would read a secret the platform holds, so it is refused even if one was stored.
    async fn secret_of(
        &self,
        row: &CredentialRow,
        field: SecretField,
    ) -> Result<SecretValue, AppError> {
        match field {
            SecretField::Inline(value) => Ok(value),
            SecretField::Reference(_) if row.owner_org.is_some() => {
                tracing::error!(credential = %row.id, "an organization's credential holds a secret reference");
                Err(AppError::Internal(
                    "an organization's credential cannot reference a platform secret",
                ))
            }
            SecretField::Reference(reference) => {
                self.secrets.resolve(&reference).await.map_err(|error| {
                    tracing::error!(credential = %row.id, %error, "a credential reference cannot be resolved");
                    AppError::Internal("a credential reference cannot be resolved")
                })
            }
        }
    }

    fn kind_refused(row: &CredentialRow) -> AppError {
        tracing::error!(credential = %row.id, kind = row.kind.name(), "the credential kind is not served by this provider");
        AppError::Internal("the credential kind is not served by this provider")
    }

    async fn key_of(
        &self,
        row: &CredentialRow,
        payload: CredentialPayload,
    ) -> Result<SecretValue, AppError> {
        let (CredentialPayload::ApiKey(api_key) | CredentialPayload::AzureApiKey(api_key)) =
            payload
        else {
            return Err(Self::kind_refused(row));
        };
        self.secret_of(row, api_key.api_key).await
    }

    /// Bedrock: every request is signed with the credential's own AWS identity. An
    /// organization's credential must carry its own access keys; the host chain is for
    /// gateway-wide credentials only.
    async fn resolve_aws(
        &self,
        deployment: &DeploymentRow,
        row: &CredentialRow,
        payload: AwsPayload,
    ) -> Result<ResolvedCredentials, AppError> {
        let static_keys = match (payload.access_key_id, payload.secret_access_key) {
            (Some(access_key), Some(secret)) => {
                let secret = self.secret_of(row, secret).await?;
                let token = match payload.session_token {
                    Some(field) => Some(self.secret_of(row, field).await?),
                    None => None,
                };
                Some((access_key, secret, token))
            }
            _ => None,
        };
        let region = deployment
            .params
            .provider
            .get(AWS_REGION_PARAM)
            .cloned()
            .unwrap_or_else(|| DEFAULT_AWS_REGION.to_owned());
        let config = AwsAuthConfig {
            region,
            static_keys,
            role_arn: payload.role_arn,
            external_id: payload.external_id,
        };
        let auth = self
            .identities
            .aws(deployment.owner_org.is_some(), config)
            .map_err(|error| {
                tracing::error!(credential = %row.id, %error, "an aws identity cannot be configured");
                AppError::Internal("an aws identity cannot be configured")
            })?;
        Ok(BedrockAdapter::sigv4_credentials(auth))
    }

    /// Azure OpenAI and Azure AI: an Azure AD token of the credential's service principal.
    async fn resolve_azure_ad(
        &self,
        row: &CredentialRow,
        payload: AzureClientSecretPayload,
    ) -> Result<ResolvedCredentials, AppError> {
        let secret = self.secret_of(row, payload.client_secret).await?;
        let failed = |error: litellm_infra_cloud_auth::CloudAuthError| {
            tracing::error!(credential = %row.id, %error, "an azure ad token cannot be obtained");
            AppError::Internal("an azure ad token cannot be obtained")
        };
        let auth = self
            .identities
            .azure_client_secret(&payload.tenant_id, &payload.client_id, &secret)
            .map_err(failed)?;
        azure::ad_credentials(&auth).await.map_err(failed)
    }

    /// The host's own cloud identity, for a gateway-wide deployment only: an organization's
    /// deployment never borrows it.
    async fn host_credentials(
        &self,
        deployment: &DeploymentRow,
    ) -> Result<ResolvedCredentials, litellm_infra_cloud_auth::CloudAuthError> {
        self.vertex
            .host_credentials(deployment.owner_org.is_some())
            .await
    }

    /// Vertex AI: the client's own key is a ready access token, a stored service account is
    /// exchanged for one, and a gateway-wide deployment without a credential uses the host's
    /// application default credentials.
    async fn resolve_vertex(
        &self,
        deployment: &DeploymentRow,
        request_key: Option<&SecretValue>,
    ) -> Result<ResolvedCredentials, AppError> {
        if let Some(token) = request_key {
            return Ok(ResolvedCredentials::GcpToken(token.clone()));
        }
        let failed = |error: litellm_infra_cloud_auth::CloudAuthError| {
            tracing::error!(%error, "a google access token cannot be obtained");
            AppError::Internal("a google access token cannot be obtained")
        };
        let Some(id) = deployment.credential_id else {
            return self.host_credentials(deployment).await.map_err(failed);
        };
        let row = self.row(deployment, id).ok_or(AppError::Internal(
            "the deployment's credential is not in the configuration",
        ))?;
        let payload = self.open(&row).await?;
        let CredentialPayload::GcpServiceAccount(account) = payload else {
            return Err(Self::kind_refused(&row));
        };
        let json = match account.service_account_json {
            None => return self.host_credentials(deployment).await.map_err(failed),
            Some(field) => self.secret_of(&row, field).await?,
        };
        self.vertex
            .service_account_credentials(&json)
            .await
            .map_err(failed)
    }

    async fn resolve_call(
        &self,
        deployment: &DeploymentRow,
        request_key: Option<&SecretValue>,
    ) -> Result<ResolvedCredentials, AppError> {
        if !self.serves(&deployment.provider) {
            return Err(AppError::Internal("no adapter serves the provider"));
        }
        if deployment.provider == vertex::PROVIDER_ID {
            return self.resolve_vertex(deployment, request_key).await;
        }
        if deployment.provider == AZURE_AI_ID
            && request_key.is_none()
            && deployment.credential_id.is_none()
        {
            return self
                .azure_ai
                .host_credentials(deployment.owner_org.is_some())
                .await
                .map_err(|error| {
                    tracing::error!(%error, "an azure ad token cannot be obtained");
                    AppError::Internal("an azure ad token cannot be obtained")
                });
        }
        let key = match (request_key, deployment.credential_id) {
            (Some(key), _) => key.clone(),
            (None, None) => return Ok(ResolvedCredentials::None),
            (None, Some(id)) => {
                let row = self.row(deployment, id).ok_or(AppError::Internal(
                    "the deployment's credential is not in the configuration",
                ))?;
                match self.open(&row).await? {
                    CredentialPayload::Aws(aws) if deployment.provider == BEDROCK_ID => {
                        return self.resolve_aws(deployment, &row, aws).await;
                    }
                    CredentialPayload::AzureClientSecret(principal)
                        if deployment.provider == AZURE_ID
                            || deployment.provider == AZURE_AI_ID =>
                    {
                        return self.resolve_azure_ad(&row, principal).await;
                    }
                    payload => self.key_of(&row, payload).await?,
                }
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
