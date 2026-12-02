//! The providers the gateway serves with and the plaintext credentials of a call (plan Task 26,
//! design §7.3, §8.13). Each adapter family crate assembles its own adapters in `all`, so a new
//! provider is registered in its crate and not here.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Duration;

use futures_util::future::BoxFuture;
use http::HeaderName;
use litellm_app::config::SnapshotHandle;
use litellm_app::error::AppError;
use litellm_app::inference::CredentialResolver;
use litellm_app::providers::aliases::{AliasError, AliasTable, Declared, builtin_aliases};
use litellm_app::providers::attestation::{AttestedSpec, ServedSpecs};
use litellm_app::providers::{CredentialStore, ProviderCredentials, TokenSources};
use litellm_app::secrets::CredentialService;
use litellm_domain::credential::{CredentialKind, CredentialPayload};
use litellm_domain::ids::{CredentialId, OrgId};
use litellm_domain::router::policy::Endpoint;
use litellm_domain::secret_ref::SecretField;
use litellm_infra_cloud_auth::CloudIdentities;
use litellm_infra_cloud_auth::aws::AwsAuthConfig;
use litellm_infra_cloud_auth::ibm_iam::IBM_IAM_ENDPOINT;
use litellm_infra_cloud_auth::token_http::TokenEgress;
use litellm_infra_http::{Egress, TrustRoots};
use litellm_infra_postgres::credentials::PgCredentialRepo;
use litellm_infra_postgres::spec_attestations::PgSpecAttestationRepo;
use litellm_infra_providers_agents::a2a::A2aDeps;
use litellm_infra_providers_anthropic::{AnthropicDeps, BetaPolicy, SkillsDeps};
use litellm_infra_providers_aws::{
    BedrockAdapter, BedrockDeps, POLLY_ID, PROVIDER_ID as BEDROCK_ID, TEXTRACT_ID,
};
use litellm_infra_providers_azure_ai::PROVIDER_ID as AZURE_AI_ID;
use litellm_infra_providers_compat::adapter::{CompatDeps, UnregisteredQuirk};
use litellm_infra_providers_compat::quirks::builtin_registry;
use litellm_infra_providers_compat::spec::KnownIds;
use litellm_infra_providers_compat::spec_loader::{self, LoadReport, LoadedSpecs};
use litellm_infra_providers_compat::validate::SpecSet;
use litellm_infra_providers_google::vertex::{self, VertexAdapter};
use litellm_infra_providers_google::{GoogleDeps, GoogleNativeDeps};
use litellm_infra_providers_native::cohere::CohereDeps;
use litellm_infra_providers_native::ollama::OllamaDeps;
use litellm_infra_providers_native::rest::RestDeps;
use litellm_infra_providers_openai::{AZURE_ID, BuildError, OpenAiDeps, azure};
use litellm_infra_secrets::{KeyRing, Resolver};
use litellm_infra_tokenizer::builtin_names;
use litellm_ports::catalog::StoredSpec;
use litellm_ports::config::{CredentialRow, DeploymentRow};
use litellm_ports::passthrough::{CredentialRefusal, PassthroughCredentials};
use litellm_ports::provider::{
    ProviderId, ProviderRegistry, RegistryError, ResolvedCredentials, TokenSource, TokenSourceError,
};
use litellm_ports::secrets::SecretResolver;
use litellm_ports::spec_attestation::SpecAttestationRepo;
use litellm_util::secret::SecretValue;
use tokio::time::{Instant, MissedTickBehavior};
use tokio_util::sync::CancellationToken;

const AWS_REGION_PARAM: &str = "region";
const GDC_ID: &str = "gdc";
const DATABRICKS_ID: &str = "databricks";
const SAP_ID: &str = "sap";
const GIGACHAT_ID: &str = litellm_infra_providers_native::gigachat::PROVIDER_ID;
const GIGACHAT_CA_PARAM: &str = litellm_infra_providers_native::gigachat::PARAM_CA_PEM;
const SAGEMAKER_ID: &str = litellm_infra_providers_native::sagemaker::PROVIDER_ID;
const OCI_ID: &str = litellm_infra_providers_native::oci::PROVIDER_ID;
const WATSONX_IDS: [&str; 2] = [
    litellm_infra_providers_native::watsonx::PROVIDER_ID,
    litellm_infra_providers_native::watsonx::TEXT_PROVIDER_ID,
];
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

/// The alias table of the built-in adapters and the specs, built once at startup.
pub(crate) fn alias_table(
    specs: &SpecSet,
    appended: &AppendedSpecs,
) -> Result<AliasTable, AliasError> {
    let spec_names = specs.iter().map(|spec| Declared {
        provider: ProviderId(spec.spec().id.clone()),
        aliases: spec.spec().aliases.clone(),
        variants: BTreeMap::new(),
    });
    AliasTable::from_adapters(
        builtin_aliases()
            .into_iter()
            .chain(spec_names)
            .chain(appended.declared()),
    )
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
    token_egress: TokenEgress,
}

fn cohere_deps(deps: &CompatDeps) -> CohereDeps {
    CohereDeps {
        http: deps.http.clone(),
        global_policy: deps.global_policy.clone(),
        prices: Arc::clone(&deps.prices),
        clock: Arc::clone(&deps.clock),
    }
}

fn rest_deps(deps: &CompatDeps, ollama: &OllamaDeps) -> RestDeps {
    RestDeps {
        http: deps.http.clone(),
        global_policy: deps.global_policy.clone(),
        prices: Arc::clone(&deps.prices),
        clock: Arc::clone(&deps.clock),
        ids: Arc::clone(&ollama.ids),
    }
}

fn agents_deps(deps: &CompatDeps, ollama: &OllamaDeps) -> A2aDeps {
    A2aDeps {
        http: deps.http.clone(),
        global_policy: deps.global_policy.clone(),
        clock: Arc::clone(&deps.clock),
        ids: Arc::clone(&ollama.ids),
    }
}

fn bedrock_deps(deps: &CompatDeps, ollama: &OllamaDeps) -> BedrockDeps {
    BedrockDeps {
        http: deps.http.clone(),
        global_policy: deps.global_policy.clone(),
        prices: Arc::clone(&deps.prices),
        clock: Arc::clone(&deps.clock),
        ids: Arc::clone(&ollama.ids),
        estimate_margin_permille: deps.estimate_margin_permille,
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
    appended: &AppendedSpecs,
    aliases: &AliasTable,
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
    let rest_deps = rest_deps(deps, &ollama);
    let agents = agents_deps(deps, &ollama);
    let google = google_deps(deps, &ollama);
    let bedrock = bedrock_deps(deps, &ollama);
    let ports = [
        litellm_infra_providers_native::all(ollama, cohere_deps(deps), rest_deps),
        litellm_infra_providers_agents::all(agents),
        litellm_infra_providers_anthropic::all(anthropic_deps(deps, &anthropic_betas), skills),
        litellm_infra_providers_openai::all(deps, openai)?,
        litellm_infra_providers_google::all(google.clone(), google_native),
        litellm_infra_providers_aws::all(bedrock)?,
        litellm_infra_providers_azure_ai::all(deps)?,
        litellm_infra_providers_compat::all(deps, specs)?,
        litellm_infra_providers_compat::appended(deps, &appended.loaded())?,
    ]
    .concat();
    Ok(Providers {
        registry: Arc::new(ProviderRegistry::new(ports)?.with_aliases(aliases.providers())?),
        vertex: VertexAdapter::new(google),
        token_egress: TokenEgress::new(
            deps.http.clone(),
            deps.global_policy.clone(),
            Egress::Direct,
        ),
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
                    identities: identities.clone(),
                }),
            ),
            (
                CredentialKind::OciApiKey,
                Arc::new(OciSource {
                    store: Arc::clone(&store),
                    identities: identities.clone(),
                }),
            ),
            (
                CredentialKind::GdchServiceAccount,
                Arc::new(GdchSource {
                    store: Arc::clone(&store),
                    identities: identities.clone(),
                    egress: self.token_egress.clone(),
                }),
            ),
            (
                CredentialKind::IbmIam,
                Arc::new(IbmIamSource {
                    store: Arc::clone(&store),
                    identities: identities.clone(),
                    egress: self.token_egress.clone(),
                }),
            ),
            (
                CredentialKind::OauthClientCredentials,
                Arc::new(ClientCredentialsSource {
                    store: Arc::clone(&store),
                    identities: identities.clone(),
                    egress: self.token_egress.clone(),
                }),
            ),
            (
                CredentialKind::DatabricksOauth,
                Arc::new(DatabricksSource {
                    store: Arc::clone(&store),
                    identities,
                    egress: self.token_egress,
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
            if ![BEDROCK_ID, SAGEMAKER_ID, POLLY_ID, TEXTRACT_ID].contains(&d.provider.as_str()) {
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

/// OCI: every request is signed with the credential's own API key. The key is the credential's for
/// every owner, so there is no host fallback.
struct OciSource {
    store: Arc<StoredCredentials>,
    identities: CloudIdentities,
}

impl TokenSource for OciSource {
    fn resolve<'a>(
        &'a self,
        row: &'a CredentialRow,
        d: &'a DeploymentRow,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, TokenSourceError>> {
        Box::pin(async move {
            if d.provider != OCI_ID {
                return Err(refused(row));
            }
            let CredentialPayload::OciApiKey(key) = self.store.open(row).await.map_err(failed)?
            else {
                return Err(refused(row));
            };
            let pem = self
                .store
                .secret(row, key.private_key_pem)
                .await
                .map_err(failed)?;
            let auth = self
                .identities
                .oci(&key.tenancy_ocid, &key.user_ocid, &key.fingerprint, &pem)
                .map_err(|error| {
                    tracing::error!(credential = %row.id, %error, "an oci identity cannot be configured");
                    TokenSourceError("an oci identity cannot be configured")
                })?;
            Ok(ResolvedCredentials::OciSignature(auth))
        })
    }
}

/// GDC: the credential's service account is exchanged for an access token of the credential's own
/// audience. The account is the credential's own for every owner, so there is no host fallback.
struct GdchSource {
    store: Arc<StoredCredentials>,
    identities: CloudIdentities,
    egress: TokenEgress,
}

impl TokenSource for GdchSource {
    fn resolve<'a>(
        &'a self,
        row: &'a CredentialRow,
        d: &'a DeploymentRow,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, TokenSourceError>> {
        Box::pin(async move {
            if d.provider != GDC_ID {
                return Err(refused(row));
            }
            let CredentialPayload::GdchServiceAccount(account) =
                self.store.open(row).await.map_err(failed)?
            else {
                return Err(refused(row));
            };
            let json = self
                .store
                .secret(row, account.service_account_json)
                .await
                .map_err(failed)?;
            let token_failed = |error: litellm_infra_cloud_auth::CloudAuthError| {
                tracing::error!(credential = %row.id, %error, "a gdch access token cannot be obtained");
                TokenSourceError("a gdch access token cannot be obtained")
            };
            let token = self
                .identities
                .gdch(&self.egress, &json, &account.audience)
                .map_err(token_failed)?
                .token()
                .await
                .map_err(token_failed)?;
            Ok(ResolvedCredentials::Header {
                name: HeaderName::from_static("authorization"),
                value: SecretValue::new(format!("Bearer {}", token.expose())),
            })
        })
    }
}

/// OAuth client credentials: the access token of the credential's client, for the providers that
/// take one (SAP AI Core, GigaChat). The credential carries its own token endpoint and secret for
/// every owner, so there is no host fallback.
struct ClientCredentialsSource {
    store: Arc<StoredCredentials>,
    identities: CloudIdentities,
    egress: TokenEgress,
}

impl TokenSource for ClientCredentialsSource {
    fn resolve<'a>(
        &'a self,
        row: &'a CredentialRow,
        d: &'a DeploymentRow,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, TokenSourceError>> {
        Box::pin(async move {
            if d.provider != SAP_ID && d.provider != GIGACHAT_ID {
                return Err(refused(row));
            }
            let CredentialPayload::OauthClientCredentials(client) =
                self.store.open(row).await.map_err(failed)?
            else {
                return Err(refused(row));
            };
            let secret = self
                .store
                .secret(row, client.client_secret)
                .await
                .map_err(failed)?;
            let token_failed = |error: litellm_infra_cloud_auth::CloudAuthError| {
                tracing::error!(credential = %row.id, %error, "an oauth access token cannot be obtained");
                TokenSourceError("an oauth access token cannot be obtained")
            };
            let token = if d.provider == GIGACHAT_ID {
                let ca_pem = d.params.provider.get(GIGACHAT_CA_PARAM).map(String::as_str);
                let egress = match ca_pem {
                    None => self.egress.clone(),
                    Some(_) if d.owner_org.is_some() => {
                        tracing::error!(credential = %row.id, "an organization's gigachat deployment names its own trust roots");
                        return Err(TokenSourceError(
                            "an organization's deployment cannot name trust roots",
                        ));
                    }
                    Some(pem) => {
                        let roots = TrustRoots::from_pem(pem.as_bytes()).map_err(|error| {
                            tracing::error!(credential = %row.id, %error, "a gigachat trust root bundle is unusable");
                            TokenSourceError("a trust root bundle is unusable")
                        })?;
                        self.egress.clone().with_trust_roots(Arc::new(roots))
                    }
                };
                self.identities
                    .gigachat(
                        &egress,
                        &client.token_endpoint,
                        &client.client_id,
                        &secret,
                        client.scope.as_deref(),
                        ca_pem,
                    )
                    .map_err(token_failed)?
                    .token()
                    .await
                    .map_err(token_failed)?
            } else {
                self.identities
                    .client_credentials(
                        &self.egress,
                        &client.token_endpoint,
                        &client.client_id,
                        &secret,
                        client.scope.as_deref(),
                    )
                    .map_err(token_failed)?
                    .token()
                    .await
                    .map_err(token_failed)?
            };
            Ok(ResolvedCredentials::Header {
                name: HeaderName::from_static("authorization"),
                value: SecretValue::new(format!("Bearer {}", token.expose())),
            })
        })
    }
}

/// IBM IAM: the credential's API key is exchanged for an access token at IBM's own endpoint, for
/// the watsonx providers. A credential that names another endpoint is refused, so the key is only
/// ever sent to IBM. The key is the credential's own for every owner, so there is no host fallback.
struct IbmIamSource {
    store: Arc<StoredCredentials>,
    identities: CloudIdentities,
    egress: TokenEgress,
}

impl TokenSource for IbmIamSource {
    fn resolve<'a>(
        &'a self,
        row: &'a CredentialRow,
        d: &'a DeploymentRow,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, TokenSourceError>> {
        Box::pin(async move {
            if !WATSONX_IDS.contains(&d.provider.as_str()) {
                return Err(refused(row));
            }
            let CredentialPayload::IbmIam(account) = self.store.open(row).await.map_err(failed)?
            else {
                return Err(refused(row));
            };
            if account
                .iam_endpoint
                .as_ref()
                .is_some_and(|endpoint| endpoint.as_str() != IBM_IAM_ENDPOINT)
            {
                tracing::error!(credential = %row.id, "an ibm iam credential names an endpoint other than IBM's");
                return Err(TokenSourceError(
                    "an ibm iam credential names an endpoint other than IBM's",
                ));
            }
            let api_key = self
                .store
                .secret(row, account.api_key)
                .await
                .map_err(failed)?;
            let token = self
                .identities
                .ibm_iam(&self.egress, &api_key)
                .token()
                .await
                .map_err(|error| {
                    tracing::error!(credential = %row.id, %error, "an ibm access token cannot be obtained");
                    TokenSourceError("an ibm access token cannot be obtained")
                })?;
            Ok(ResolvedCredentials::Header {
                name: HeaderName::from_static("authorization"),
                value: SecretValue::new(format!("Bearer {}", token.expose())),
            })
        })
    }
}

/// Databricks: the access token of the credential's service principal. The token is minted for the
/// credential's workspace, so it is only sent to a deployment whose base URL is that workspace.
struct DatabricksSource {
    store: Arc<StoredCredentials>,
    identities: CloudIdentities,
    egress: TokenEgress,
}

impl TokenSource for DatabricksSource {
    fn resolve<'a>(
        &'a self,
        row: &'a CredentialRow,
        d: &'a DeploymentRow,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, TokenSourceError>> {
        Box::pin(async move {
            if d.provider != DATABRICKS_ID {
                return Err(refused(row));
            }
            let CredentialPayload::DatabricksOauth(principal) =
                self.store.open(row).await.map_err(failed)?
            else {
                return Err(refused(row));
            };
            let Endpoint::Url { base_url } = &d.endpoint else {
                return Err(refused(row));
            };
            let secret = self
                .store
                .secret(row, principal.client_secret)
                .await
                .map_err(failed)?;
            let token_failed = |error: litellm_infra_cloud_auth::CloudAuthError| {
                tracing::error!(credential = %row.id, %error, "a databricks access token cannot be obtained");
                TokenSourceError("a databricks access token cannot be obtained")
            };
            let auth = self
                .identities
                .databricks_m2m(&self.egress, &principal.host, &principal.client_id, &secret)
                .map_err(token_failed)?;
            if !auth.serves(base_url) {
                tracing::error!(credential = %row.id, "a databricks credential is bound to another workspace than the deployment's");
                return Err(TokenSourceError(
                    "the credential is bound to another workspace",
                ));
            }
            let token = auth.token().await.map_err(token_failed)?;
            Ok(ResolvedCredentials::Header {
                name: HeaderName::from_static("authorization"),
                value: SecretValue::new(format!("Bearer {}", token.expose())),
            })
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

/// How often the appended spec directories are read again.
const SPEC_RELOAD_PERIOD: Duration = Duration::from_secs(10);

/// The specs appended from `providers.spec_dirs` as served now (design §7.4.6). The adapters are
/// built once, from the specs loaded at startup; a later reload keeps the served view current:
/// which names a spec serves and which spec is attested. A changed or new spec gets its adapter at
/// the next start.
pub(crate) struct AppendedSpecs {
    dirs: Vec<PathBuf>,
    builtin_known: KnownIds,
    tokenizers: Vec<&'static str>,
    /// The ids and aliases the adapters were built for.
    adapters: Mutex<BTreeSet<String>>,
    registry: OnceLock<Arc<ProviderRegistry>>,
    current: Mutex<LoadedSpecs>,
}

impl AppendedSpecs {
    /// Loads the directories with no attestation known yet: an `attested` spec is served as
    /// unattested until [`AppendedSpecs::refresh`] has read the attestations.
    pub(crate) fn load(dirs: &[PathBuf], builtin: &SpecSet) -> Arc<AppendedSpecs> {
        let tokenizers = builtin_names();
        let builtin_known = builtin.known();
        let (loaded, _) = spec_loader::load(
            dirs,
            &builtin_known,
            &tokenizers,
            builtin_registry(),
            &|_, _| false,
            &LoadedSpecs::default(),
        );
        Arc::new(AppendedSpecs {
            dirs: dirs.to_vec(),
            builtin_known,
            tokenizers,
            adapters: Mutex::new(BTreeSet::new()),
            registry: OnceLock::new(),
            current: Mutex::new(loaded),
        })
    }

    pub(crate) fn loaded(&self) -> LoadedSpecs {
        lock(&self.current).clone()
    }

    /// The rows an activated price catalog pins.
    pub(crate) fn stored(&self) -> Vec<StoredSpec> {
        lock(&self.current).stored()
    }

    /// The appended specs' aliases for the alias table.
    pub(crate) fn declared(&self) -> Vec<Declared> {
        lock(&self.current)
            .iter()
            .map(|spec| Declared {
                provider: ProviderId(spec.spec().id.clone()),
                aliases: spec.spec().aliases.clone(),
                variants: BTreeMap::new(),
            })
            .collect()
    }

    /// Records which names the built adapters serve and hands over the registry they are in.
    pub(crate) fn built(&self, registry: &Arc<ProviderRegistry>) {
        *lock(&self.adapters) = lock(&self.current).names();
        let _ = self.registry.set(Arc::clone(registry));
    }

    /// Reads the directories again with the attestations in force. The ids of the built-in
    /// adapters, native ones included, stay unavailable to a file.
    pub(crate) fn refresh(&self, attested: &BTreeSet<(String, [u8; 32])>) -> LoadReport {
        let adapters = lock(&self.adapters).clone();
        let known = match self.registry.get() {
            Some(registry) => self.builtin_known.with(
                registry
                    .ids()
                    .map(|id| id.0.clone())
                    .filter(|id| !adapters.contains(id)),
            ),
            None => self.builtin_known.clone(),
        };
        let mut current = lock(&self.current);
        let (loaded, report) = spec_loader::load(
            &self.dirs,
            &known,
            &self.tokenizers,
            builtin_registry(),
            &|id, hash| attested.contains(&(id.to_owned(), *hash)),
            &current,
        );
        *current = loaded;
        report
    }

    /// Reads the attestations and the directories every [`SPEC_RELOAD_PERIOD`] until `stop`.
    pub(crate) async fn reload_loop(
        self: Arc<Self>,
        attestations: PgSpecAttestationRepo,
        stop: CancellationToken,
    ) {
        let mut ticker =
            tokio::time::interval_at(Instant::now() + SPEC_RELOAD_PERIOD, SPEC_RELOAD_PERIOD);
        ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                () = stop.cancelled() => return,
                _ = ticker.tick() => self.reload_once(&attestations).await,
            }
        }
    }

    async fn reload_once(&self, attestations: &PgSpecAttestationRepo) {
        let attested = match attestations.attested_hashes().await {
            Ok(attested) => attested,
            Err(error) => {
                tracing::error!(event = "spec_attestations_unreadable", %error);
                return;
            }
        };
        let report = self.refresh(&attested);
        if !report.loaded.is_empty() || !report.unavailable.is_empty() {
            tracing::warn!(
                event = "appended_provider_specs_changed",
                loaded = ?report.loaded,
                unavailable = ?report.unavailable,
                "the adapter of a loaded spec is rebuilt at the next start"
            );
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl ServedSpecs for AppendedSpecs {
    fn attested(&self, name: &str) -> Option<AttestedSpec> {
        lock(&self.current).attested(name)
    }

    fn serves(&self, provider: &str) -> bool {
        lock(&self.current).names().contains(provider) || !lock(&self.adapters).contains(provider)
    }
}
