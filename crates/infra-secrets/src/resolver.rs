use std::time::Duration;

use jiff::Timestamp;
use litellm_domain::secret_ref::SecretRef;
use litellm_infra_http::HttpClients;
use litellm_ports::secrets::{SecretError, SecretResolver};

use crate::{ReadCache, backends};
use litellm_util::secret::SecretValue;

#[derive(Debug, Clone, Default)]
pub struct AwsSecretsConfig {}
#[derive(Debug, Clone, Default)]
pub struct GcpSecretsConfig {}
#[derive(Debug, Clone, Default)]
pub struct AzureSecretsConfig {}
#[derive(Debug, Clone, Default)]
pub struct VaultConfig {}
#[derive(Debug, Clone, Default)]
pub struct CyberArkConfig {}

#[derive(Debug, Clone)]
pub struct SecretsConfig {
    pub cache_ttl: Duration,
    pub aws: Option<AwsSecretsConfig>,
    pub gcp: Option<GcpSecretsConfig>,
    pub azure: Option<AzureSecretsConfig>,
    pub vault: Option<VaultConfig>,
    pub cyberark: Option<CyberArkConfig>,
}

/// Upper bound on cached remote secrets.
const CACHE_MAX_ENTRIES: u64 = 4096;

/// Dispatches a `SecretRef` to its backend; remote results go through the read cache.
pub struct Resolver {
    cfg: SecretsConfig,
    cache: ReadCache,
    http: HttpClients,
}

impl Resolver {
    pub fn new(cfg: SecretsConfig, http: HttpClients) -> Result<Resolver, SecretError> {
        let cache = ReadCache::new(cfg.cache_ttl, CACHE_MAX_ENTRIES);
        Ok(Resolver { cfg, cache, http })
    }

    /// Remote backends are added by Tasks 16 and 17; until then every configured or
    /// unconfigured remote backend reports itself as not configured.
    async fn fetch_remote(&self, r: &SecretRef) -> Result<SecretValue, SecretError> {
        Err(SecretError::BackendNotConfigured(backend_name(r)))
    }
}

fn backend_name(r: &SecretRef) -> &'static str {
    match r {
        SecretRef::Env { .. } => "env",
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
