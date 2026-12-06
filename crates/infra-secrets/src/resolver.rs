use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::secret_ref::SecretRef;
use litellm_infra_cloud_auth::aws::{AwsAuth, AwsAuthConfig};
use litellm_infra_cloud_auth::azure::{AzureAuth, AzureCloud};
use litellm_infra_cloud_auth::gcp::GcpAuth;
use litellm_infra_http::{HttpClients, UrlPolicy};
use litellm_ports::secrets::{SecretError, SecretProbe, SecretResolver};
use url::Url;

use crate::ReadCache;
use crate::backends::cyberark::{self, CyberArk};
use crate::backends::vault::{self, Vault};
use crate::backends::{
    self, Transport, aws_kms, aws_sm, azure_kv, credentials_unavailable, env_credential, gcp_kms,
    gcp_sm, malformed,
};
use litellm_util::secret::SecretValue;

/// AWS Secrets Manager and KMS. Credentials come from the default chain, optionally on top of
/// an assumed role (see `litellm_infra_cloud_auth::aws::AwsAuthConfig`).
#[derive(Debug, Clone)]
pub struct AwsSecretsConfig {
    pub region: String,
    pub role_arn: Option<String>,
    pub external_id: Option<String>,
}

/// GCP Secret Manager and KMS. `service_account_json` must be a `secret://env/<VAR>`
/// reference; absent means application default credentials.
#[derive(Debug, Clone, Default)]
pub struct GcpSecretsConfig {
    pub service_account_json: Option<SecretRef>,
}

/// Azure Key Vault. All three fields set means a service principal (`client_secret` must be a
/// `secret://env/<VAR>` reference); none set means the default credential chain.
#[derive(Debug, Clone, Default)]
pub struct AzureSecretsConfig {
    pub tenant_id: Option<String>,
    pub client_id: Option<String>,
    pub client_secret: Option<SecretRef>,
}

/// HashiCorp Vault / OpenBao KV v2. Every credential reference must be `secret://env/<VAR>`.
#[derive(Debug, Clone)]
pub struct VaultConfig {
    pub addr: Url,
    pub namespace: Option<String>,
    pub auth: VaultAuth,
}

#[derive(Debug, Clone)]
pub enum VaultAuth {
    Token {
        token: SecretRef,
    },
    AppRole {
        role_id: String,
        secret_id: SecretRef,
        /// Auth mount, `approle` by default in Vault.
        mount: String,
    },
    /// TLS certificate login: `cert_pem_path` is the client certificate chain, `key` holds
    /// its PEM private key.
    Cert {
        cert_pem_path: PathBuf,
        key: SecretRef,
        role: Option<String>,
        /// Auth mount, `cert` by default in Vault.
        mount: String,
    },
}

/// CyberArk Conjur. `api_key` must be a `secret://env/<VAR>` reference.
#[derive(Debug, Clone)]
pub struct CyberArkConfig {
    pub url: Url,
    pub account: String,
    pub login: String,
    pub api_key: SecretRef,
}

#[derive(Debug, Clone)]
pub struct SecretsConfig {
    pub cache_ttl: Duration,
    pub aws: Option<AwsSecretsConfig>,
    pub gcp: Option<GcpSecretsConfig>,
    pub azure: Option<AzureSecretsConfig>,
    pub vault: Option<VaultConfig>,
    pub cyberark: Option<CyberArkConfig>,
}

/// Replaces the platform defaults of the cloud backends: the outbound policy (production is
/// `UrlPolicy::public_only()`), service endpoints (private endpoints, local fixtures) and
/// pre-built credentials. Every `None` keeps the default derived from `SecretsConfig`.
#[derive(Default)]
pub struct BackendOverrides {
    pub policy: UrlPolicy,
    pub aws_sm_endpoint: Option<Url>,
    pub aws_kms_endpoint: Option<Url>,
    pub gcp_endpoint: Option<Url>,
    /// Vault name to endpoint; a vault without an entry keeps its default host.
    pub azure_endpoints: BTreeMap<String, Url>,
    pub aws_auth: Option<Arc<AwsAuth>>,
    pub gcp_auth: Option<Arc<GcpAuth>>,
    pub azure_auth: Option<Arc<AzureAuth>>,
}

/// Upper bound on cached remote secrets.
const CACHE_MAX_ENTRIES: u64 = 4096;
const GCP_SCOPE: &str = "https://www.googleapis.com/auth/cloud-platform";
const AZURE_SCOPE: &str = "https://vault.azure.net/.default";

struct AwsState {
    auth: Arc<AwsAuth>,
    region: String,
    sm_endpoint: Url,
    kms_endpoint: Url,
}

struct GcpState {
    auth: Arc<GcpAuth>,
    sm_endpoint: Option<Url>,
    kms_endpoint: Option<Url>,
}

struct AzureState {
    auth: Arc<AzureAuth>,
    endpoints: BTreeMap<String, Url>,
}

/// Dispatches a `SecretRef` to its backend; remote results go through the read cache.
pub struct Resolver {
    cfg: SecretsConfig,
    cache: ReadCache,
    transport: Transport,
    http: HttpClients,
    aws: Option<AwsState>,
    gcp: Option<GcpState>,
    azure: Option<AzureState>,
    vault: Option<Vault>,
    cyberark: Option<CyberArk>,
}

impl Resolver {
    pub fn new(cfg: SecretsConfig, http: HttpClients) -> Result<Resolver, SecretError> {
        Self::with_overrides(cfg, http, BackendOverrides::default())
    }

    pub fn with_overrides(
        cfg: SecretsConfig,
        http: HttpClients,
        overrides: BackendOverrides,
    ) -> Result<Resolver, SecretError> {
        let aws = cfg
            .aws
            .as_ref()
            .map(|c| aws_state(c, &overrides))
            .transpose()?;
        let gcp = cfg
            .gcp
            .as_ref()
            .map(|c| gcp_state(c, &overrides))
            .transpose()?;
        let azure = cfg
            .azure
            .as_ref()
            .map(|c| azure_state(c, &overrides))
            .transpose()?;
        let vault = cfg.vault.as_ref().map(Vault::new).transpose()?;
        let cyberark = cfg.cyberark.as_ref().map(CyberArk::new).transpose()?;
        let cache = ReadCache::new(cfg.cache_ttl, CACHE_MAX_ENTRIES);
        let transport = Transport::new(http.clone(), overrides.policy);
        Ok(Resolver {
            cfg,
            cache,
            transport,
            http,
            aws,
            gcp,
            azure,
            vault,
            cyberark,
        })
    }

    async fn fetch_remote(&self, r: &SecretRef) -> Result<SecretValue, SecretError> {
        let t = &self.transport;
        match r {
            SecretRef::AwsSm {
                secret_id,
                json_key,
                version_stage,
            } => {
                let aws = require(self.aws.as_ref(), aws_sm::BACKEND)?;
                aws_sm::read(
                    t,
                    &aws.auth,
                    &aws.sm_endpoint,
                    &aws.region,
                    secret_id,
                    json_key.as_deref(),
                    version_stage.as_deref(),
                )
                .await
            }
            SecretRef::AwsKms { ciphertext_b64 } => {
                let aws = require(self.aws.as_ref(), aws_kms::BACKEND)?;
                aws_kms::read(t, &aws.auth, &aws.kms_endpoint, &aws.region, ciphertext_b64).await
            }
            SecretRef::GcpSm {
                project,
                secret,
                version,
            } => {
                let gcp = require(self.gcp.as_ref(), gcp_sm::BACKEND)?;
                let token = gcp_token(gcp, gcp_sm::BACKEND).await?;
                let endpoint = gcp
                    .sm_endpoint
                    .as_ref()
                    .map_or_else(gcp_sm::default_endpoint, |u| Ok(u.clone()))?;
                gcp_sm::read(t, &endpoint, &token, project, secret, version.as_deref()).await
            }
            SecretRef::GcpKms {
                key_name,
                ciphertext_b64,
            } => {
                let gcp = require(self.gcp.as_ref(), gcp_kms::BACKEND)?;
                let token = gcp_token(gcp, gcp_kms::BACKEND).await?;
                let endpoint = gcp
                    .kms_endpoint
                    .as_ref()
                    .map_or_else(gcp_kms::default_endpoint, |u| Ok(u.clone()))?;
                gcp_kms::read(t, &endpoint, &token, key_name, ciphertext_b64).await
            }
            SecretRef::AzureKv {
                vault,
                name,
                version,
            } => {
                let azure = require(self.azure.as_ref(), azure_kv::BACKEND)?;
                let base = azure_kv::base_url(&azure.endpoints, vault)?;
                let token = azure
                    .auth
                    .token(AZURE_SCOPE)
                    .await
                    .map_err(|_| credentials_unavailable(azure_kv::BACKEND))?;
                azure_kv::read(t, &base, &token, name, version.as_deref()).await
            }
            SecretRef::Vault { mount, path, field } => {
                require(self.vault.as_ref(), vault::BACKEND)?
                    .read(t, mount, path, field)
                    .await
            }
            SecretRef::CyberArk { account, kind, id } => {
                require(self.cyberark.as_ref(), cyberark::BACKEND)?
                    .read(t, account, kind, id)
                    .await
            }
            // Neither is a remote backend: `env` is read in `resolve`, and `file` only through
            // the bootstrap view, so a runtime caller (org credential, probe) is refused.
            SecretRef::Env { .. } | SecretRef::File { .. } => {
                Err(SecretError::BackendNotConfigured(backend_name(r)))
            }
        }
    }
}

fn require<'a, T>(state: Option<&'a T>, backend: &'static str) -> Result<&'a T, SecretError> {
    state.ok_or(SecretError::BackendNotConfigured(backend))
}

fn aws_state(
    cfg: &AwsSecretsConfig,
    overrides: &BackendOverrides,
) -> Result<AwsState, SecretError> {
    let auth = match &overrides.aws_auth {
        Some(auth) => Arc::clone(auth),
        None => Arc::new(
            AwsAuth::new(AwsAuthConfig {
                region: cfg.region.clone(),
                static_keys: None,
                role_arn: cfg.role_arn.clone(),
                external_id: cfg.external_id.clone(),
            })
            .map_err(|_| malformed("aws", "invalid configuration"))?,
        ),
    };
    let endpoint = |over: &Option<Url>, default: fn(&str) -> Result<Url, SecretError>| match over {
        Some(url) => Ok(url.clone()),
        None => default(&cfg.region),
    };
    Ok(AwsState {
        auth,
        region: cfg.region.clone(),
        sm_endpoint: endpoint(&overrides.aws_sm_endpoint, aws_sm::default_endpoint)?,
        kms_endpoint: endpoint(&overrides.aws_kms_endpoint, aws_kms::default_endpoint)?,
    })
}

fn gcp_state(
    cfg: &GcpSecretsConfig,
    overrides: &BackendOverrides,
) -> Result<GcpState, SecretError> {
    let auth = match (&overrides.gcp_auth, &cfg.service_account_json) {
        (Some(auth), _) => Arc::clone(auth),
        (None, Some(reference)) => {
            let json = env_credential(reference)?;
            Arc::new(
                GcpAuth::from_service_account_json(&json, &[GCP_SCOPE])
                    .map_err(|_| malformed("gcp", "invalid service account"))?,
            )
        }
        (None, None) => Arc::new(
            GcpAuth::application_default(&[GCP_SCOPE])
                .map_err(|_| malformed("gcp", "invalid default credentials"))?,
        ),
    };
    Ok(GcpState {
        auth,
        sm_endpoint: overrides.gcp_endpoint.clone(),
        kms_endpoint: overrides.gcp_endpoint.clone(),
    })
}

fn azure_state(
    cfg: &AzureSecretsConfig,
    overrides: &BackendOverrides,
) -> Result<AzureState, SecretError> {
    let auth = match (
        &overrides.azure_auth,
        (&cfg.tenant_id, &cfg.client_id, &cfg.client_secret),
    ) {
        (Some(auth), _) => Arc::clone(auth),
        (None, (Some(tenant), Some(client), Some(secret))) => {
            let secret = env_credential(secret)?;
            Arc::new(
                AzureAuth::client_secret(tenant, client, &secret, AzureCloud::Public)
                    .map_err(|_| malformed("azure", "invalid service principal"))?,
            )
        }
        (None, (None, None, None)) => Arc::new(
            AzureAuth::default_chain()
                .map_err(|_| malformed("azure", "invalid default credentials"))?,
        ),
        (None, _) => {
            return Err(malformed(
                "azure",
                "tenant_id, client_id and client_secret must be set together",
            ));
        }
    };
    Ok(AzureState {
        auth,
        endpoints: overrides.azure_endpoints.clone(),
    })
}

async fn gcp_token(state: &GcpState, backend: &'static str) -> Result<SecretValue, SecretError> {
    state
        .auth
        .token()
        .await
        .map_err(|_| credentials_unavailable(backend))
}

fn backend_name(r: &SecretRef) -> &'static str {
    match r {
        SecretRef::Env { .. } => "env",
        SecretRef::File { .. } => "file",
        SecretRef::AwsSm { .. } => "aws-sm",
        SecretRef::AwsKms { .. } => "aws-kms",
        SecretRef::GcpSm { .. } => "gcp-sm",
        SecretRef::GcpKms { .. } => "gcp-kms",
        SecretRef::AzureKv { .. } => "azure-kv",
        SecretRef::Vault { .. } => "vault",
        SecretRef::CyberArk { .. } => "cyberark",
    }
}

impl std::fmt::Debug for Resolver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Resolver")
            .field("cache_ttl", &self.cfg.cache_ttl)
            .field("http", &self.http)
            .finish_non_exhaustive()
    }
}

impl SecretProbe for Resolver {
    /// Reads the reference from its backend without the read cache: a cached success would
    /// answer for a backend that is down. The value is dropped here.
    async fn probe(&self, r: &SecretRef) -> Result<(), SecretError> {
        self.fetch_remote(r).await.map(drop)
    }
}

impl SecretResolver for Resolver {
    async fn resolve(&self, r: &SecretRef) -> Result<SecretValue, SecretError> {
        if let SecretRef::Env { var } = r {
            return backends::env::read(var);
        }
        let key = r.to_string();
        if let Some(hit) = self.cache.get(&key, Timestamp::now()) {
            return Ok(hit);
        }
        let value = self.fetch_remote(r).await?;
        self.cache.insert(&key, value.clone(), Timestamp::now());
        Ok(value)
    }
}

impl Resolver {
    /// The view that resolves the bootstrap and platform configuration: it reads
    /// `secret://file/` references from the host and hands every other reference to the
    /// runtime resolver. Only startup code holds it; org credentials and admin-API references
    /// go through [`Resolver`] itself, which refuses `secret://file/` (design §8.13, ruling 54).
    pub fn bootstrap(&self) -> BootstrapSecrets<'_> {
        BootstrapSecrets { runtime: self }
    }
}

/// See [`Resolver::bootstrap`]. A file is read on every call, never cached, so a refresh of
/// the configuration rereads it like the other backends.
#[derive(Debug, Clone, Copy)]
pub struct BootstrapSecrets<'a> {
    runtime: &'a Resolver,
}

impl SecretResolver for BootstrapSecrets<'_> {
    async fn resolve(&self, r: &SecretRef) -> Result<SecretValue, SecretError> {
        match r {
            SecretRef::File { path } => backends::file::read(path),
            _ => self.runtime.resolve(r).await,
        }
    }
}
