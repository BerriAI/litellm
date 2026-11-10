//! The providers the gateway serves with and the plaintext credentials of a call (plan Task 26,
//! design §7.3, §8.13). Part A registers the adapters of the built-in OpenAI-compatible specs;
//! the native adapters (ollama, Task 32) and the endpoint family adapters of P4 (OpenAI and Azure
//! OpenAI, Gemini, Anthropic skills; Task 27) are added to [`build`].

use std::collections::BTreeSet;
use std::sync::Arc;

use futures_util::future::BoxFuture;
use http::HeaderName;
use litellm_app::config::SnapshotHandle;
use litellm_app::error::AppError;
use litellm_app::inference::CredentialResolver;
use litellm_app::providers::{CredentialStore, ProviderCredentials, TokenSources};
use litellm_app::secrets::CredentialService;
use litellm_domain::credential::{CredentialKind, CredentialPayload};
use litellm_domain::ids::{CredentialId, OrgId};
use litellm_domain::secret_ref::SecretField;
use litellm_infra_cloud_auth::CloudIdentities;
use litellm_infra_cloud_auth::aws::AwsAuthConfig;
use litellm_infra_postgres::credentials::PgCredentialRepo;
use litellm_infra_providers_anthropic::{
    AnthropicAdapter, AnthropicDeps, BetaPolicy, SkillsAdapter, SkillsDeps,
};
use litellm_infra_providers_aws::{BedrockAdapter, BedrockDeps, PROVIDER_ID as BEDROCK_ID};
use litellm_infra_providers_azure_ai::{AzureAiAdapter, PROVIDER_ID as AZURE_AI_ID};
use litellm_infra_providers_compat::adapter::{CompatAdapter, CompatDeps, UnregisteredQuirk};
use litellm_infra_providers_compat::validate::SpecSet;
use litellm_infra_providers_google::gemini::GeminiAdapter;
use litellm_infra_providers_google::vertex::{self, VertexAdapter};
use litellm_infra_providers_google::{GoogleAdapter, GoogleDeps, GoogleNativeDeps};
use litellm_infra_providers_native::cohere::{CohereAdapter, CohereDeps};
use litellm_infra_providers_native::ollama::{OllamaAdapter, OllamaDeps};
use litellm_infra_providers_openai::{
    AZURE_ID, AzureOpenAiAdapter, BuildError, Flavor, OpenAiAdapter, OpenAiDeps, OpenAiFamilies,
    azure,
};
use litellm_infra_secrets::{KeyRing, Resolver};
use litellm_ports::config::{CredentialRow, DeploymentRow};
use litellm_ports::passthrough::{CredentialRefusal, PassthroughCredentials};
use litellm_ports::provider::{
    ProviderId, ProviderRegistry, RegistryError, ResolvedCredentials, TokenSource, TokenSourceError,
};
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

/// What the native and family adapters are built from.
pub(crate) struct NativeDeps {
    pub(crate) ollama: OllamaDeps,
    pub(crate) openai: OpenAiDeps,
    pub(crate) google: GoogleNativeDeps,
    pub(crate) anthropic: SkillsDeps,
}

/// The registry of the providers calls are routed to, and the Vertex adapter that exchanges a
/// stored service account for a token.
pub(crate) struct Providers {
    pub(crate) registry: Arc<ProviderRegistry>,
    vertex: VertexAdapter,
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
    native: NativeDeps,
    anthropic_betas: BTreeSet<String>,
) -> Result<Providers, ProvidersError> {
    let NativeDeps {
        ollama,
        openai,
        google: google_native,
        anthropic: skills,
    } = native;
    let google = google_deps(deps, &ollama);
    let bedrock = bedrock_deps(deps, &ollama);
    let mut ports = vec![
        OllamaAdapter::new(ollama.clone()).ports(),
        AnthropicAdapter::new(anthropic_deps(deps, &anthropic_betas))
            .ports()
            .join(SkillsAdapter::new(skills).ports()),
        OpenAiAdapter::openai(deps)?
            .ports()
            .join(OpenAiFamilies::new(Flavor::OpenAi, openai.clone()).ports()),
        AzureOpenAiAdapter::azure(deps)?
            .ports()
            .join(OpenAiFamilies::new(Flavor::Azure, openai).ports()),
        GeminiAdapter::new(google.clone())
            .ports()
            .join(GoogleAdapter::new(google_native).ports()),
        VertexAdapter::new(google.clone()).ports(),
        BedrockAdapter::new(bedrock.clone()).ports(),
        AzureAiAdapter::new(deps)?.ports(),
        CohereAdapter::new(cohere_deps(deps)).ports(),
    ];
    for spec in specs.iter() {
        ports.push(CompatAdapter::new(deps.clone(), Arc::clone(spec))?.ports());
    }
    Ok(Providers {
        registry: Arc::new(ProviderRegistry::new(ports)?),
        vertex: VertexAdapter::new(google),
    })
}

impl Providers {
    /// The credential resolver over this registry, reading credentials from `snapshot`.
    pub(crate) fn credentials(
        self,
        snapshot: SnapshotHandle,
        service: Arc<CredentialService<PgCredentialRepo, Arc<KeyRing>>>,
        secrets: Arc<Resolver>,
    ) -> ProductionCredentials {
        let store = Arc::new(StoredCredentials {
            snapshot: snapshot.clone(),
            service,
            secrets,
        });
        let identities = CloudIdentities::new();
        let sources: TokenSources = TokenSources::from([
            (
                CredentialKind::Aws,
                Arc::new(AwsSource {
                    store: Arc::clone(&store),
                    identities: identities.clone(),
                }) as Arc<dyn TokenSource>,
            ),
            (
                CredentialKind::AzureClientSecret,
                Arc::new(AzureAdSource {
                    store: Arc::clone(&store),
                    identities,
                }),
            ),
            (
                CredentialKind::GcpServiceAccount,
                Arc::new(GcpSource {
                    store: Arc::clone(&store),
                    registry: Arc::clone(&self.registry),
                    vertex: self.vertex,
                }),
            ),
        ]);
        ProductionCredentials {
            snapshot,
            creds: ProviderCredentials::new(self.registry, store, sources),
        }
    }
}

fn refused(row: &CredentialRow) -> TokenSourceError {
    tracing::error!(credential = %row.id, kind = row.kind.name(), "the credential kind is not served by this provider");
    TokenSourceError("the credential kind is not served by this provider")
}

fn failed(error: AppError) -> TokenSourceError {
    match error {
        AppError::Internal(message) => TokenSourceError(message),
        _ => TokenSourceError("a stored credential cannot be used"),
    }
}

/// The stored credentials of the configuration snapshot, opened through the credential service
/// (whose plaintext cache is keyed by version).
struct StoredCredentials {
    snapshot: SnapshotHandle,
    service: Arc<CredentialService<PgCredentialRepo, Arc<KeyRing>>>,
    secrets: Arc<Resolver>,
}

impl CredentialStore for StoredCredentials {
    fn row(&self, deployment: &DeploymentRow, id: CredentialId) -> Option<CredentialRow> {
        let snapshot = self.snapshot.load();
        let rows = match deployment.owner_org {
            None => &snapshot.global.credentials,
            Some(org) => &snapshot.orgs.get(&org)?.credentials,
        };
        rows.iter().find(|row| row.id == id).cloned()
    }

    fn open<'a>(
        &'a self,
        row: &'a CredentialRow,
    ) -> BoxFuture<'a, Result<CredentialPayload, AppError>> {
        Box::pin(async move {
            self.service.open(row).await.map_err(|error| {
                tracing::error!(credential = %row.id, %error, "a stored credential cannot be opened");
                AppError::Internal("a stored credential cannot be opened")
            })
        })
    }

    /// An organization's credential is self-contained: a reference would read a secret the
    /// platform holds, so it is refused even if one was stored.
    fn secret<'a>(
        &'a self,
        row: &'a CredentialRow,
        field: SecretField,
    ) -> BoxFuture<'a, Result<SecretValue, AppError>> {
        Box::pin(async move {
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
        })
    }
}

/// Bedrock: every request is signed with the credential's own AWS identity. An organization's
/// credential must carry its own access keys; the host chain is for gateway-wide credentials only.
struct AwsSource {
    store: Arc<StoredCredentials>,
    identities: CloudIdentities,
}

impl TokenSource for AwsSource {
    fn resolve<'a>(
        &'a self,
        row: &'a CredentialRow,
        d: &'a DeploymentRow,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, TokenSourceError>> {
        Box::pin(async move {
            if d.provider != BEDROCK_ID {
                return Err(refused(row));
            }
            let CredentialPayload::Aws(payload) = self.store.open(row).await.map_err(failed)?
            else {
                return Err(refused(row));
            };
            let static_keys = match (payload.access_key_id, payload.secret_access_key) {
                (Some(access_key), Some(secret)) => {
                    let secret = self.store.secret(row, secret).await.map_err(failed)?;
                    let token = match payload.session_token {
                        Some(field) => Some(self.store.secret(row, field).await.map_err(failed)?),
                        None => None,
                    };
                    Some((access_key, secret, token))
                }
                _ => None,
            };
            let region = d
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
                .aws(d.owner_org.is_some(), config)
                .map_err(|error| {
                    tracing::error!(credential = %row.id, %error, "an aws identity cannot be configured");
                    TokenSourceError("an aws identity cannot be configured")
                })?;
            Ok(BedrockAdapter::sigv4_credentials(auth))
        })
    }
}

/// Azure OpenAI and Azure AI: an Azure AD token of the credential's service principal.
struct AzureAdSource {
    store: Arc<StoredCredentials>,
    identities: CloudIdentities,
}

impl TokenSource for AzureAdSource {
    fn resolve<'a>(
        &'a self,
        row: &'a CredentialRow,
        d: &'a DeploymentRow,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, TokenSourceError>> {
        Box::pin(async move {
            if d.provider != AZURE_ID && d.provider != AZURE_AI_ID {
                return Err(refused(row));
            }
            let CredentialPayload::AzureClientSecret(principal) =
                self.store.open(row).await.map_err(failed)?
            else {
                return Err(refused(row));
            };
            let secret = self
                .store
                .secret(row, principal.client_secret)
                .await
                .map_err(failed)?;
            let token_failed = |error: litellm_infra_cloud_auth::CloudAuthError| {
                tracing::error!(credential = %row.id, %error, "an azure ad token cannot be obtained");
                TokenSourceError("an azure ad token cannot be obtained")
            };
            let auth = self
                .identities
                .azure_client_secret(&principal.tenant_id, &principal.client_id, &secret)
                .map_err(token_failed)?;
            azure::ad_credentials(&auth).await.map_err(token_failed)
        })
    }
}

/// Vertex AI: a stored service account is exchanged for an access token. An account without a
/// key file means the host's application default credentials, for a gateway-wide deployment only.
struct GcpSource {
    store: Arc<StoredCredentials>,
    registry: Arc<ProviderRegistry>,
    vertex: VertexAdapter,
}

impl TokenSource for GcpSource {
    fn resolve<'a>(
        &'a self,
        row: &'a CredentialRow,
        d: &'a DeploymentRow,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, TokenSourceError>> {
        Box::pin(async move {
            if d.provider != vertex::PROVIDER_ID {
                return Err(refused(row));
            }
            let CredentialPayload::GcpServiceAccount(account) =
                self.store.open(row).await.map_err(failed)?
            else {
                return Err(refused(row));
            };
            let token_failed = |error: litellm_infra_cloud_auth::CloudAuthError| {
                tracing::error!(%error, "a google access token cannot be obtained");
                TokenSourceError("a google access token cannot be obtained")
            };
            let Some(field) = account.service_account_json else {
                return self.host(d).await;
            };
            let json = self.store.secret(row, field).await.map_err(failed)?;
            self.vertex
                .service_account_credentials(&json)
                .await
                .map_err(token_failed)
        })
    }
}

impl GcpSource {
    async fn host(&self, d: &DeploymentRow) -> Result<ResolvedCredentials, TokenSourceError> {
        let host = (d.owner_org.is_none())
            .then(|| {
                self.registry
                    .get(&ProviderId(vertex::PROVIDER_ID.to_owned()))
                    .and_then(|ports| ports.provider().host_credentials(d))
            })
            .flatten();
        match host {
            Some(host) => host.await,
            None => {
                tracing::error!(
                    "an organization's vertex ai deployment has no service account of its own"
                );
                Err(TokenSourceError("a google access token cannot be obtained"))
            }
        }
    }
}

/// Resolves the credentials of a call from the configuration snapshot: the deployment's stored
/// credential, or the client's own key of a BYOK request, and the stored key of a passthrough.
pub(crate) struct ProductionCredentials {
    snapshot: SnapshotHandle,
    creds: ProviderCredentials,
}

impl ProductionCredentials {
    /// How many providers this resolver formats credentials for.
    pub(crate) fn provider_count(&self) -> usize {
        self.creds.provider_count()
    }
}

impl CredentialResolver for ProductionCredentials {
    fn resolve<'a>(
        &'a self,
        deployment: &'a DeploymentRow,
        request_key: Option<&'a SecretValue>,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, AppError>> {
        CredentialResolver::resolve(&self.creds, deployment, request_key)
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
            let payload = self
                .creds
                .open(&row)
                .await
                .map_err(|_| CredentialRefusal::Unusable)?;
            let key = self
                .creds
                .api_key(&row, payload)
                .await
                .map_err(|_| CredentialRefusal::Unusable)?;
            match row
                .allowed_provider
                .as_deref()
                .filter(|provider| self.creds.serves(provider))
            {
                Some(provider) => self
                    .creds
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
