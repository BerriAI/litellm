//! The providers the gateway serves with and the plaintext credentials of a call (plan Task 26,
//! design §7.3, §8.13). Each adapter family crate assembles its own adapters in `all`, so a new
//! provider is registered in its crate and not here.

use std::collections::BTreeMap;
use std::sync::Arc;

use std::time::Duration;

use futures_util::future::BoxFuture;
use http::HeaderName;
use litellm_app::config::SnapshotHandle;
use litellm_app::error::AppError;
use litellm_app::inference::CredentialResolver;
use litellm_app::providers::aliases::{AliasError, AliasTable, Declared, builtin_aliases};
use litellm_app::providers::{CredentialStore, ProviderCredentials, TokenSources};
use litellm_app::secrets::CredentialService;
use litellm_domain::credential::{
    CredentialKind, CredentialPayload, DatabricksOauthPayload, WorkloadIdentityPayload,
    WorkloadProvider,
};
use litellm_domain::ids::{CredentialId, OrgId, UserId};
use litellm_domain::router::policy::Endpoint;
use litellm_domain::secret_ref::SecretField;
use litellm_infra_cloud_auth::CloudIdentities;
use litellm_infra_cloud_auth::aws::AwsAuthConfig;
use litellm_infra_cloud_auth::ibm_iam::IBM_IAM_ENDPOINT;
use litellm_infra_cloud_auth::token_http::TokenEgress;
use litellm_infra_cloud_auth::workload_identity::FederationTarget;
use litellm_infra_http::{Egress, TrustRoots};
use litellm_infra_postgres::credentials::PgCredentialRepo;
use litellm_infra_postgres::spec_attestations::PgSpecAttestationRepo;
use litellm_infra_providers_agents::AgentDeps;
use litellm_infra_providers_agents::platforms::DATABRICKS_AGENT_ID;
use litellm_infra_providers_anthropic::{
    AnthropicDeps, BetaPolicy, PROVIDER_ID as ANTHROPIC_ID, SkillsDeps,
};
use litellm_infra_providers_aws::{BedrockAdapter, BedrockDeps, SIGNED_PROVIDERS as AWS_SIGNED};
use litellm_infra_providers_azure_ai::agents::PROVIDER_ID as AZURE_AI_AGENTS_ID;
use litellm_infra_providers_azure_ai::{PROVIDER_ID as AZURE_AI_ID, ad_scope};
use litellm_infra_providers_compat::adapter::{CompatDeps, UnregisteredQuirk};
use litellm_infra_providers_compat::appended::AppendedSpecs;
use litellm_infra_providers_compat::validate::SpecSet;
use litellm_infra_providers_google::agent_engine;
use litellm_infra_providers_google::vertex::{self, VertexAdapter};
use litellm_infra_providers_google::{GoogleDeps, GoogleNativeDeps};
use litellm_infra_providers_media::riva::RivaDeps;
use litellm_infra_providers_media::{meta_realtime, soniox_realtime};
use litellm_infra_providers_native::cohere::CohereDeps;
use litellm_infra_providers_native::ollama::OllamaDeps;
use litellm_infra_providers_native::ragflow;
use litellm_infra_providers_native::rest::RestDeps;
use litellm_infra_providers_openai::{AZURE_ID, BuildError, OPENAI_ID, OpenAiDeps, azure};
use litellm_infra_providers_vector::{OPENSEARCH_ID, VectorDeps};
use litellm_infra_secrets::{KeyRing, Resolver};
use litellm_ports::config::{CredentialRow, DeploymentRow};
use litellm_ports::passthrough::{CredentialRefusal, PassthroughCredentials};
use litellm_ports::provider::{
    BetaPlacements, ProviderId, ProviderRegistry, RegistryError, ResolvedCredentials, TokenSource,
    TokenSourceError,
};
use litellm_ports::secrets::SecretResolver;
use litellm_ports::session::SocketDialer;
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
            .chain(
                appended
                    .aliases()
                    .into_iter()
                    .map(|(id, aliases)| Declared {
                        provider: ProviderId(id),
                        aliases,
                        variants: BTreeMap::new(),
                    }),
            ),
    )
}

/// What the native and family adapters are built from.
pub(crate) struct NativeDeps {
    pub(crate) ollama: OllamaDeps,
    pub(crate) openai: OpenAiDeps,
    pub(crate) google: GoogleNativeDeps,
    pub(crate) anthropic: SkillsDeps,
    pub(crate) media: RivaDeps,
    /// The WebSocket dialer of the realtime sessions joined to a compat adapter (Soniox).
    pub(crate) sockets: Arc<dyn SocketDialer>,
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

fn agents_deps(deps: &CompatDeps, ollama: &OllamaDeps) -> AgentDeps {
    AgentDeps {
        http: deps.http.clone(),
        global_policy: deps.global_policy.clone(),
        clock: Arc::clone(&deps.clock),
        ids: Arc::clone(&ollama.ids),
        prices: Arc::clone(&deps.prices),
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

fn vector_deps(deps: &CompatDeps) -> VectorDeps {
    VectorDeps {
        http: deps.http.clone(),
        global_policy: deps.global_policy.clone(),
        clock: Arc::clone(&deps.clock),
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

fn anthropic_deps(deps: &CompatDeps, betas: BetaPolicy) -> AnthropicDeps {
    AnthropicDeps {
        http: deps.http.clone(),
        global_policy: deps.global_policy.clone(),
        prices: Arc::clone(&deps.prices),
        clock: Arc::clone(&deps.clock),
        betas,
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
    anthropic_betas: BetaPolicy,
    hosted_betas: Arc<dyn BetaPlacements>,
) -> Result<Providers, ProvidersError> {
    let NativeDeps {
        ollama,
        openai,
        google: google_native,
        anthropic: skills,
        media,
        sockets,
    } = native;
    let rest_deps = rest_deps(deps, &ollama);
    let agents = agents_deps(deps, &ollama);
    let google = google_deps(deps, &ollama);
    let bedrock = bedrock_deps(deps, &ollama);
    let ports = [
        litellm_infra_providers_native::all(ollama, cohere_deps(deps), rest_deps.clone()),
        litellm_infra_providers_media::all(media),
        litellm_infra_providers_agents::all(agents),
        litellm_infra_providers_vector::all(vector_deps(deps)),
        litellm_infra_providers_anthropic::all(anthropic_deps(deps, anthropic_betas), skills),
        litellm_infra_providers_openai::all(deps, openai)?,
        litellm_infra_providers_google::all(
            google.clone(),
            google_native,
            Arc::clone(&hosted_betas),
        ),
        litellm_infra_providers_aws::all(bedrock, Arc::clone(&hosted_betas))?,
        litellm_infra_providers_azure_ai::all(deps, hosted_betas)?,
        ragflow::joined(
            meta_realtime::joined(
                soniox_realtime::joined(
                    litellm_infra_providers_compat::all(deps, specs)?,
                    &sockets,
                ),
                &sockets,
            ),
            &rest_deps,
        ),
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
        callers: Arc<dyn litellm_app::providers::CallerTokens>,
    ) -> ProductionCredentials {
        let store = Arc::new(StoredCredentials {
            snapshot: snapshot.clone(),
            service,
            secrets,
        });
        let identities = CloudIdentities::new();
        let databricks = Arc::new(DatabricksSource {
            store: Arc::clone(&store),
            identities: identities.clone(),
            egress: self.token_egress.clone(),
        });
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
                CredentialKind::WorkloadIdentity,
                Arc::new(WorkloadIdentitySource {
                    store: Arc::clone(&store),
                    identities: identities.clone(),
                    egress: self.token_egress.clone(),
                }),
            ),
            (
                CredentialKind::DatabricksOauth,
                Arc::clone(&databricks) as Arc<dyn TokenSource>,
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
            creds: ProviderCredentials::new(self.registry, store, sources).with_callers(callers),
            databricks,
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

/// Bedrock and every other AWS provider (`SIGNED_PROVIDERS` of the AWS crate, sagemaker and the
/// OpenSearch vector store): every
/// request is signed with the credential's own AWS identity. An organization's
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
            let provider = d.provider.as_str();
            if !AWS_SIGNED.contains(&provider) && ![SAGEMAKER_ID, OPENSEARCH_ID].contains(&provider)
            {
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

/// Azure OpenAI, Azure AI and its Agent Service: an Azure AD token of the credential's service
/// principal, for the scope `ad_scope` names for the deployment's provider.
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
            if ![AZURE_ID, AZURE_AI_ID, AZURE_AI_AGENTS_ID].contains(&d.provider.as_str()) {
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
            azure::ad_credentials(&auth, ad_scope(&d.provider))
                .await
                .map_err(token_failed)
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

/// Workload identity federation (design §7.3.5, E-P5T14-6): the gateway host's identity JWT,
/// read from the credential's `token_file`, is exchanged at the provider's fixed endpoint for an
/// access token sent as a bearer. Only the provider the credential federates with is served
/// (Anthropic or OpenAI). The JWT is the host's identity, so only a gateway-wide credential of a
/// gateway-wide deployment uses it: an organization never borrows it.
struct WorkloadIdentitySource {
    store: Arc<StoredCredentials>,
    identities: CloudIdentities,
    egress: TokenEgress,
}

/// The federation a workload identity credential names, for the provider it federates with.
fn federation_target(
    payload: WorkloadIdentityPayload,
) -> Option<(&'static str, FederationTarget, std::path::PathBuf)> {
    let token_file = std::path::PathBuf::from(payload.token_file);
    let (provider, target) = match payload.provider {
        WorkloadProvider::Anthropic => (
            ANTHROPIC_ID,
            FederationTarget::Anthropic {
                federation_rule_id: payload.federation_rule_id?,
                organization_id: payload.organization_id?,
                service_account_id: payload.service_account_id?,
                workspace_id: payload.workspace_id,
            },
        ),
        WorkloadProvider::Openai => (
            OPENAI_ID,
            FederationTarget::Openai {
                identity_provider_id: payload.identity_provider_id?,
                service_account_id: payload.service_account_id?,
            },
        ),
    };
    Some((provider, target, token_file))
}

impl TokenSource for WorkloadIdentitySource {
    fn resolve<'a>(
        &'a self,
        row: &'a CredentialRow,
        d: &'a DeploymentRow,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, TokenSourceError>> {
        Box::pin(async move {
            if row.owner_org.is_some() || d.owner_org.is_some() {
                tracing::error!(credential = %row.id, "an organization's deployment cannot use the gateway host's workload identity");
                return Err(TokenSourceError(
                    "an organization's deployment cannot use the gateway host's workload identity",
                ));
            }
            let CredentialPayload::WorkloadIdentity(payload) =
                self.store.open(row).await.map_err(failed)?
            else {
                return Err(refused(row));
            };
            let Some((provider, target, token_file)) = federation_target(payload) else {
                tracing::error!(credential = %row.id, "a workload identity credential names an incomplete federation");
                return Err(TokenSourceError(
                    "a workload identity credential names an incomplete federation",
                ));
            };
            if d.provider != provider {
                return Err(refused(row));
            }
            let token_failed = |error: litellm_infra_cloud_auth::CloudAuthError| {
                tracing::error!(credential = %row.id, %error, "a workload identity access token cannot be obtained");
                TokenSourceError("a workload identity access token cannot be obtained")
            };
            let token = self
                .identities
                .workload_identity(&self.egress, target, &token_file)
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

/// Databricks and Databricks agents: the access token of the credential's service principal. The token is minted for the
/// credential's workspace, so it is only sent to a deployment whose base URL is that workspace.
struct DatabricksSource {
    store: Arc<StoredCredentials>,
    identities: CloudIdentities,
    egress: TokenEgress,
}

impl DatabricksSource {
    /// The access token of the credential's service principal as an `authorization` header, for a
    /// request to `target`. A token is minted for one workspace and is never sent to another
    /// address.
    async fn bearer(
        &self,
        row: &CredentialRow,
        principal: DatabricksOauthPayload,
        target: &url::Url,
    ) -> Result<ResolvedCredentials, TokenSourceError> {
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
        if !auth.serves(target) {
            tracing::error!(credential = %row.id, "a databricks credential is bound to another workspace than the target");
            return Err(TokenSourceError(
                "the credential is bound to another workspace",
            ));
        }
        let token = auth.token().await.map_err(token_failed)?;
        Ok(ResolvedCredentials::Header {
            name: HeaderName::from_static("authorization"),
            value: SecretValue::new(format!("Bearer {}", token.expose())),
        })
    }
}

impl TokenSource for DatabricksSource {
    fn resolve<'a>(
        &'a self,
        row: &'a CredentialRow,
        d: &'a DeploymentRow,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, TokenSourceError>> {
        Box::pin(async move {
            if d.provider != DATABRICKS_ID && d.provider != DATABRICKS_AGENT_ID {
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
            self.bearer(row, principal, base_url).await
        })
    }
}

/// Vertex AI and its Agent Engine: a stored service account is exchanged for an access token. An
/// account without a key file means the host's application default credentials, for a gateway-wide
/// deployment only.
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
            if ![vertex::PROVIDER_ID, agent_engine::PROVIDER_ID].contains(&d.provider.as_str()) {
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
                    .get(&ProviderId(d.provider.clone()))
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
    databricks: Arc<DatabricksSource>,
}

impl ProductionCredentials {
    /// How many providers this resolver formats credentials for.
    pub(crate) fn provider_count(&self) -> usize {
        self.creds.provider_count()
    }

    /// The credential `credential` among those of `owner` (the gateway-wide ones for `None`),
    /// never another owner's or a user's own, when it may be sent to `origin`.
    fn owned_row(
        &self,
        owner: Option<OrgId>,
        credential: CredentialId,
        origin: &str,
    ) -> Result<CredentialRow, CredentialRefusal> {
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
        Ok(row)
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

    fn resolve_for<'a>(
        &'a self,
        deployment: &'a DeploymentRow,
        request_key: Option<&'a SecretValue>,
        user: Option<UserId>,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, AppError>> {
        CredentialResolver::resolve_for(&self.creds, deployment, request_key, user)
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
            let row = self.owned_row(owner, credential, origin)?;
            let payload = self
                .creds
                .open(&row)
                .await
                .map_err(|_| CredentialRefusal::Unusable)?;
            if let CredentialPayload::DatabricksOauth(principal) = payload {
                let target = url::Url::parse(origin).map_err(|_| CredentialRefusal::Unusable)?;
                return self
                    .databricks
                    .bearer(&row, principal, &target)
                    .await
                    .map_err(|_| CredentialRefusal::Unusable);
            }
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

    /// The deployment's own credential through the same resolver the inference calls use (the
    /// provider adapter's key format and the token sources of its credential kind). The credential
    /// is first found among the deployment owner's own, its origins checked; an Azure AD token is
    /// sent only to an Azure resource host.
    fn resolve_deployment<'a>(
        &'a self,
        deployment: &'a DeploymentRow,
        origin: &'a str,
    ) -> BoxFuture<'a, Result<ResolvedCredentials, CredentialRefusal>> {
        Box::pin(async move {
            let credential = deployment
                .credential_id
                .ok_or(CredentialRefusal::NotOwned)?;
            self.owned_row(deployment.owner_org, credential, origin)?;
            let resolved = CredentialResolver::resolve(&self.creds, deployment, None)
                .await
                .map_err(|error| {
                    tracing::error!(deployment = %deployment.id, %error, "passthrough_deployment_credential_unusable");
                    CredentialRefusal::Unusable
                })?;
            if matches!(resolved, ResolvedCredentials::AzureAd(_)) {
                let target = url::Url::parse(origin).map_err(|_| CredentialRefusal::Unusable)?;
                if !azure::ad_host_allowed(&target) {
                    return Err(CredentialRefusal::OriginNotAllowed);
                }
            }
            Ok(resolved)
        })
    }
}

/// How often the appended spec directories are read again.
const SPEC_RELOAD_PERIOD: Duration = Duration::from_secs(10);

/// Reads the attestations and the appended spec directories every [`SPEC_RELOAD_PERIOD`] until
/// `stop`, so every instance serves the same view of the appended specs.
pub(crate) async fn reload_appended_specs(
    specs: Arc<AppendedSpecs>,
    attestations: PgSpecAttestationRepo,
    stop: CancellationToken,
) {
    let mut ticker =
        tokio::time::interval_at(Instant::now() + SPEC_RELOAD_PERIOD, SPEC_RELOAD_PERIOD);
    ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            () = stop.cancelled() => return,
            _ = ticker.tick() => reload_once(&specs, &attestations).await,
        }
    }
}

async fn reload_once(specs: &AppendedSpecs, attestations: &PgSpecAttestationRepo) {
    let attested = match attestations.attested_hashes().await {
        Ok(attested) => attested,
        Err(error) => {
            tracing::error!(event = "spec_attestations_unreadable", %error);
            return;
        }
    };
    let report = specs.refresh(&attested);
    if !report.loaded.is_empty() || !report.unavailable.is_empty() {
        tracing::warn!(
            event = "appended_provider_specs_changed",
            loaded = ?report.loaded,
            unavailable = ?report.unavailable,
            "the adapter of a loaded spec is rebuilt at the next start"
        );
    }
}

/// The personal-connection token service of the call path.
pub(crate) type PersonalCallTokens = litellm_app::admin::provider_connections::PersonalTokens<
    litellm_infra_postgres::provider_connections::PgPersonalConnections,
    crate::ops_wiring::SharedSealer,
    litellm_infra_redis::RedisPersonalTokens,
    crate::ops_wiring::ConnectionFlows,
    litellm_app::SystemClock,
>;

/// The delegated-token source the MCP gateway fills once its per-user credential service exists;
/// until then (or on an instance without the MCP gateway) a delegated call is refused.
#[derive(Clone, Default)]
pub(crate) struct LateDelegated(
    pub(crate) Arc<std::sync::OnceLock<Arc<dyn litellm_app::mcp::credentials::DelegatedTokens>>>,
);

/// The calling user's own tokens of the call path (design §7.3.5, user ruling 28 of 2026-12-04):
/// personal connections for `per_user_oauth` credentials, the MCP per-user credential store for
/// delegated OAuth. Every miss refuses the call.
pub(crate) struct ServerCallerTokens {
    pub(crate) personal: PersonalCallTokens,
    pub(crate) delegated: LateDelegated,
}

/// The deployment parameter (`params.provider`) naming the MCP server whose per-user delegated
/// OAuth token a call carries.
pub(crate) const MCP_SERVER_PARAM: &str = "mcp_server";

fn not_connected(provider: &str) -> AppError {
    AppError::InvalidRequest {
        reason: format!("connect your own {provider} account before calling this model"),
    }
}

impl ServerCallerTokens {
    async fn personal(
        &self,
        user: litellm_domain::ids::UserId,
        d: &DeploymentRow,
        row: Option<&CredentialRow>,
    ) -> Result<SecretValue, AppError> {
        use litellm_app::admin::provider_connections::PersonalTokenError;
        let row = row.ok_or(AppError::Internal(
            "the deployment's credential is not a personal credential of its provider",
        ))?;
        match self.personal.token(user, row.id).await {
            Ok(token) => Ok(token),
            Err(PersonalTokenError::NotConnected | PersonalTokenError::ReauthRequired) => {
                Err(not_connected(&d.provider))
            }
            Err(PersonalTokenError::Unavailable) => Err(AppError::Internal(
                "the caller's provider token is unavailable",
            )),
        }
    }

    async fn delegated(
        &self,
        user: litellm_domain::ids::UserId,
        d: &DeploymentRow,
    ) -> Result<SecretValue, AppError> {
        let server = d
            .params
            .provider
            .get(MCP_SERVER_PARAM)
            .and_then(|id| id.parse::<litellm_domain::ids::McpServerId>().ok())
            .ok_or(AppError::Internal(
                "the deployment names no mcp server for its delegated token",
            ))?;
        let source = self.delegated.0.get().ok_or(AppError::Internal(
            "no source of delegated tokens is configured",
        ))?;
        match source.delegated(user, server).await {
            Ok(Some(token)) => Ok(token),
            Ok(None) => Err(not_connected(&d.provider)),
            Err(error) => {
                tracing::warn!(%error, provider = %d.provider, "a delegated token could not be read");
                Err(AppError::Internal(
                    "the caller's delegated token is unavailable",
                ))
            }
        }
    }
}

impl litellm_app::providers::CallerTokens for ServerCallerTokens {
    fn token<'a>(
        &'a self,
        kind: litellm_ports::provider::CallerCredential,
        user: litellm_domain::ids::UserId,
        d: &'a DeploymentRow,
        row: Option<&'a CredentialRow>,
    ) -> BoxFuture<'a, Result<SecretValue, AppError>> {
        use litellm_ports::provider::CallerCredential;
        Box::pin(async move {
            match kind {
                CallerCredential::PersonalConnection => self.personal(user, d, row).await,
                CallerCredential::DelegatedOauth => self.delegated(user, d).await,
                CallerCredential::Deployment => Err(AppError::Internal(
                    "a deployment credential is not a caller's own token",
                )),
            }
        })
    }
}
