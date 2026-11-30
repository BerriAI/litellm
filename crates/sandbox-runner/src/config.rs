//! Runner bootstrap configuration (design §8.10.13). Loaded from a TOML file, never from the
//! environment; unknown keys are refused.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

use litellm_domain::sandbox::quota::Quotas;

use crate::code_exec::CodeExecConfig;
use crate::harness::HarnessConfig;
use litellm_util::secret::SecretValue;
use serde::Deserialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Environment {
    Development,
    Production,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    Local,
    Docker,
    Kubernetes,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TlsConfig {
    pub server_cert_path: PathBuf,
    pub server_key_path: PathBuf,
    pub client_ca_path: PathBuf,
    pub allowed_client_sans: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuotaConfig {
    pub per_org: u32,
    pub per_user: u32,
    pub platform: u32,
    pub retry_after_secs: u64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocalConfig {
    pub work_root: PathBuf,
    pub command_dirs: Vec<PathBuf>,
    pub helper_path: Option<PathBuf>,
    #[serde(default)]
    pub allow_unenforced_egress: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LimitsConfig {
    pub max_cpu_millis: u32,
    pub max_memory_mib: u32,
    pub max_pids: u32,
    pub max_tmp_disk_mib: u32,
    pub max_lifetime_secs: u64,
    pub max_idle_ttl_secs: u64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunnerConfig {
    pub environment: Environment,
    pub listen: SocketAddr,
    pub public_base_url: String,
    pub database_url: SecretValue,
    pub holder: String,
    pub tls: TlsConfig,
    pub gateway_keys_path: PathBuf,
    pub envelope_key_path: PathBuf,
    #[serde(default)]
    pub allowed_commands: Vec<String>,
    #[serde(default)]
    pub allowed_registries: Vec<String>,
    #[serde(default)]
    pub package_mirrors: Vec<String>,
    pub quotas: QuotaConfig,
    pub limits: LimitsConfig,
    pub backend: BackendKind,
    pub local: Option<LocalConfig>,
    pub max_frame_bytes: usize,
    #[serde(default)]
    pub harness: Option<HarnessConfig>,
    #[serde(default)]
    pub code_exec: Option<CodeExecConfig>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ConfigError {
    #[error("the configuration is not valid TOML for the runner: {0}")]
    Parse(String),
    #[error("the local backend is refused when environment is production")]
    LocalInProduction,
    #[error(
        "the local harness and code execution workloads are refused when environment is production"
    )]
    LocalWorkloadInProduction,
    #[error("backend local needs a [local] section")]
    MissingLocal,
    #[error("`{0}` must be greater than zero")]
    Zero(&'static str),
    #[error("tls.allowed_client_sans must not be empty")]
    NoClientSans,
}

impl RunnerConfig {
    pub fn parse(text: &str) -> Result<RunnerConfig, ConfigError> {
        let config: RunnerConfig =
            toml::from_str(text).map_err(|e| ConfigError::Parse(e.message().to_owned()))?;
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.backend == BackendKind::Local {
            if self.environment == Environment::Production {
                return Err(ConfigError::LocalInProduction);
            }
            if self.local.is_none() {
                return Err(ConfigError::MissingLocal);
            }
        }
        let local_workload =
            self.harness.is_some() || self.code_exec.as_ref().is_some_and(|c| c.local.is_some());
        if local_workload && self.environment == Environment::Production {
            return Err(ConfigError::LocalWorkloadInProduction);
        }
        if self.tls.allowed_client_sans.is_empty() {
            return Err(ConfigError::NoClientSans);
        }
        let positives: [(&'static str, u64); 6] = [
            ("quotas.per_org", self.quotas.per_org.into()),
            ("quotas.per_user", self.quotas.per_user.into()),
            ("quotas.platform", self.quotas.platform.into()),
            ("max_frame_bytes", self.max_frame_bytes as u64),
            ("limits.max_lifetime_secs", self.limits.max_lifetime_secs),
            ("limits.max_idle_ttl_secs", self.limits.max_idle_ttl_secs),
        ];
        match positives.iter().find(|(_, value)| *value == 0) {
            Some((name, _)) => Err(ConfigError::Zero(name)),
            None => Ok(()),
        }
    }

    pub fn quotas(&self) -> Quotas {
        Quotas {
            per_org: self.quotas.per_org,
            per_user: self.quotas.per_user,
            platform: self.quotas.platform,
            retry_after: Duration::from_secs(self.quotas.retry_after_secs),
        }
    }
}
