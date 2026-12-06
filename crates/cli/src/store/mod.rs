//! Profiles (`config.toml`, no secrets) and credentials (`credentials.toml`, mode 0600).
//!
//! No system keyring crate is in the dependency lock, so credentials live in the 0600 file
//! store on every platform that has file modes; elsewhere the store is unsupported and the
//! `LITELLM_API_KEY` variable is the way to authenticate.

mod file;
mod keyring;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use litellm_util::secret::SecretValue;
use serde::{Deserialize, Serialize};
use url::Url;

pub use file::{FileStore, check_private_mode, write_private};
pub use keyring::{BackendError, KeyringStore, SecretBackend, open as open_store};

pub const CONFIG_DIR_VAR: &str = "LITELLM_CONFIG_DIR";
pub const API_KEY_VAR: &str = "LITELLM_API_KEY";
const HOME_VAR: &str = "HOME";
const CONFIG_FILE: &str = "config.toml";
pub const DEFAULT_PROFILE: &str = "default";
/// Config keys a user may set. A secret is never one of them.
pub const CONFIG_KEYS: [&str; 4] = ["base_url", "ca_bundle", "default_model", "team_id"];

#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error(
        "{path} has mode {mode:o}, which is wider than 0600 (0700 for a directory); fix it with chmod and retry"
    )]
    InsecurePermissions { path: PathBuf, mode: u32 },
    #[error("cannot write under {path}; set LITELLM_CONFIG_DIR to a writable directory")]
    Unwritable { path: PathBuf },
    #[error("the credential store is not supported on this platform; use LITELLM_API_KEY")]
    Unsupported,
    #[error("neither LITELLM_CONFIG_DIR nor HOME is set")]
    NoHome,
    #[error("{path} is not valid: {reason}")]
    Invalid { path: PathBuf, reason: String },
    #[error("`{0}` is not a settable key (settable: base_url, ca_bundle, default_model, team_id)")]
    UnknownKey(String),
    #[error("io error on {path}: {kind}")]
    Io {
        path: PathBuf,
        kind: std::io::ErrorKind,
    },
}

/// Where environment values come from, so tests can hand in a fixed table.
pub trait EnvSource {
    fn var(&self, key: &str) -> Option<String>;
}

/// The one place the client CLI reads its process environment (`LITELLM_API_KEY`,
/// `LITELLM_CONFIG_DIR`, `HOME`, `CODEX_HOME`): P11 plan S2 and Task 14, design §8.27.1. The CLI
/// runs on the user's machine; the gateway's own configuration never comes from the environment.
/// Listed in the strict scan's `CRATE_ENV_READS`.
pub struct ProcessEnv;

impl EnvSource for ProcessEnv {
    fn var(&self, key: &str) -> Option<String> {
        std::env::var(key).ok().filter(|v| !v.is_empty())
    }
}

/// `LITELLM_CONFIG_DIR`, else `$HOME/.config/litellm`.
pub fn config_dir(env: &dyn EnvSource) -> Result<PathBuf, StoreError> {
    if let Some(dir) = env.var(CONFIG_DIR_VAR) {
        return Ok(PathBuf::from(dir));
    }
    let home = env.var(HOME_VAR).ok_or(StoreError::NoHome)?;
    Ok(Path::new(&home).join(".config").join("litellm"))
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Profile {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<Url>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ca_bundle: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub team_id: Option<String>,
}

impl Profile {
    pub fn get(&self, key: &str) -> Result<Option<String>, StoreError> {
        Ok(match key {
            "base_url" => self.base_url.as_ref().map(Url::to_string),
            "ca_bundle" => self.ca_bundle.as_ref().map(|p| p.display().to_string()),
            "default_model" => self.default_model.clone(),
            "team_id" => self.team_id.clone(),
            other => return Err(StoreError::UnknownKey(other.to_owned())),
        })
    }

    pub fn set(&mut self, key: &str, value: Option<&str>) -> Result<(), StoreError> {
        let invalid = |reason: &str| StoreError::Invalid {
            path: PathBuf::from(key),
            reason: reason.to_owned(),
        };
        match key {
            "base_url" => {
                self.base_url = match value {
                    Some(text) => {
                        let url = Url::parse(text).map_err(|_| invalid("not a url"))?;
                        litellm_client::check_base_url(&url)
                            .map_err(|e| invalid(&e.to_string()))?;
                        Some(url)
                    }
                    None => None,
                }
            }
            "ca_bundle" => self.ca_bundle = value.map(PathBuf::from),
            "default_model" => self.default_model = value.map(str::to_owned),
            "team_id" => self.team_id = value.map(str::to_owned),
            other => return Err(StoreError::UnknownKey(other.to_owned())),
        }
        Ok(())
    }
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct ConfigFile {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    default_profile: Option<String>,
    #[serde(default)]
    profiles: BTreeMap<String, Profile>,
}

/// The `config.toml` of a config directory.
pub struct ConfigStore {
    dir: PathBuf,
}

impl ConfigStore {
    pub fn new(dir: PathBuf) -> ConfigStore {
        ConfigStore { dir }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn read(&self) -> Result<ConfigFile, StoreError> {
        let path = self.dir.join(CONFIG_FILE);
        match std::fs::read_to_string(&path) {
            Ok(text) => toml::from_str(&text).map_err(|e| StoreError::Invalid {
                path,
                reason: e.message().to_owned(),
            }),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(ConfigFile::default()),
            Err(e) => Err(StoreError::Io {
                path,
                kind: e.kind(),
            }),
        }
    }

    pub fn profile(&self, name: &str) -> Result<Profile, StoreError> {
        Ok(self.read()?.profiles.remove(name).unwrap_or_default())
    }

    pub fn default_profile_name(&self) -> Result<String, StoreError> {
        Ok(self
            .read()?
            .default_profile
            .unwrap_or_else(|| DEFAULT_PROFILE.to_owned()))
    }

    pub fn update(
        &self,
        name: &str,
        change: impl FnOnce(&mut Profile) -> Result<(), StoreError>,
    ) -> Result<(), StoreError> {
        let mut file = self.read()?;
        change(file.profiles.entry(name.to_owned()).or_default())?;
        let text = toml::to_string(&file).map_err(|e| StoreError::Invalid {
            path: self.dir.join(CONFIG_FILE),
            reason: e.to_string(),
        })?;
        write_private(&self.dir.join(CONFIG_FILE), text.as_bytes())
    }
}

/// What a login leaves on disk.
#[derive(Debug, Clone)]
pub struct StoredCredentials {
    pub client_id: String,
    pub access_token: SecretValue,
    pub refresh_token: Option<SecretValue>,
    pub expires_at: u64,
    pub subject: String,
}

/// A virtual key saved for a tool, with its expiry (unix seconds) when the gateway gave one.
#[derive(Debug, Clone)]
pub struct SavedKey {
    pub secret: SecretValue,
    pub expires_at: Option<u64>,
}

/// Credentials and the per-agent virtual keys, per profile.
pub trait CredentialStore {
    fn load(&self, profile: &str) -> Result<Option<StoredCredentials>, StoreError>;
    fn save(&self, profile: &str, creds: &StoredCredentials) -> Result<(), StoreError>;
    fn delete(&self, profile: &str) -> Result<(), StoreError>;
    fn load_key(&self, profile: &str, name: &str) -> Result<Option<SavedKey>, StoreError>;
    fn save_key(&self, profile: &str, name: &str, key: &SavedKey) -> Result<(), StoreError>;
}
