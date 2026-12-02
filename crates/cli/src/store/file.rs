use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use litellm_util::secret::SecretValue;
use serde::{Deserialize, Serialize};

use super::{CredentialStore, SavedKey, StoreError, StoredCredentials};

const CREDENTIALS_FILE: &str = "credentials.toml";

fn io_error(path: &Path, error: &std::io::Error) -> StoreError {
    match error.kind() {
        std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::ReadOnlyFilesystem => {
            StoreError::Unwritable {
                path: path.to_owned(),
            }
        }
        kind => StoreError::Io {
            path: path.to_owned(),
            kind,
        },
    }
}

#[cfg(unix)]
mod mode {
    use std::fs::OpenOptions;
    use std::io::Write;
    use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
    use std::path::Path;

    use crate::store::StoreError;

    use super::io_error;

    pub fn mode_of(path: &Path) -> Result<Option<u32>, StoreError> {
        match std::fs::metadata(path) {
            Ok(meta) => Ok(Some(meta.permissions().mode() & 0o777)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(io_error(path, &e)),
        }
    }

    /// Refuses a file or directory that group or others can touch. It never loosens or tightens.
    pub fn check(path: &Path) -> Result<(), StoreError> {
        match mode_of(path)? {
            Some(mode) if mode & 0o077 != 0 => Err(StoreError::InsecurePermissions {
                path: path.to_owned(),
                mode,
            }),
            _ => Ok(()),
        }
    }

    pub fn ensure_dir(dir: &Path) -> Result<(), StoreError> {
        if dir.exists() {
            return check(dir);
        }
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)
            .map_err(|e| io_error(dir, &e))
    }

    /// Writes through a 0600 temporary file in the same directory and renames it into place.
    pub fn write(path: &Path, bytes: &[u8]) -> Result<(), StoreError> {
        if let Some(dir) = path.parent() {
            ensure_dir(dir)?;
        }
        let temporary = path.with_extension("tmp");
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&temporary)
            .map_err(|e| io_error(&temporary, &e))?;
        file.write_all(bytes)
            .and_then(|()| file.sync_all())
            .map_err(|e| io_error(&temporary, &e))?;
        std::fs::set_permissions(&temporary, std::fs::Permissions::from_mode(0o600))
            .map_err(|e| io_error(&temporary, &e))?;
        std::fs::rename(&temporary, path).map_err(|e| io_error(path, &e))
    }
}

#[cfg(not(unix))]
mod mode {
    use std::path::Path;

    use crate::store::StoreError;

    pub fn check(_path: &Path) -> Result<(), StoreError> {
        Err(StoreError::Unsupported)
    }

    pub fn write(_path: &Path, _bytes: &[u8]) -> Result<(), StoreError> {
        Err(StoreError::Unsupported)
    }
}

/// Fails when `path` (a file or directory) is readable or writable by group or others.
pub fn check_private_mode(path: &Path) -> Result<(), StoreError> {
    mode::check(path)
}

/// Replaces `path` with `bytes` at mode 0600, creating its directory at 0700.
pub fn write_private(path: &Path, bytes: &[u8]) -> Result<(), StoreError> {
    mode::write(path, bytes)
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct FileData {
    #[serde(default)]
    profiles: BTreeMap<String, ProfileData>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct ProfileData {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    oauth: Option<OAuthData>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    keys: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    key_expiry: BTreeMap<String, u64>,
}

#[derive(Debug, Serialize, Deserialize)]
struct OAuthData {
    client_id: String,
    access_token: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    refresh_token: Option<String>,
    expires_at: u64,
    subject: String,
}

/// The 0600 file store. Each read first checks the file and its directory modes.
pub struct FileStore {
    path: PathBuf,
}

impl FileStore {
    pub fn new(dir: &Path) -> FileStore {
        FileStore {
            path: dir.join(CREDENTIALS_FILE),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn read(&self) -> Result<FileData, StoreError> {
        if let Some(dir) = self.path.parent() {
            mode::check(dir)?;
        }
        mode::check(&self.path)?;
        match std::fs::read_to_string(&self.path) {
            Ok(text) => toml::from_str(&text).map_err(|e| StoreError::Invalid {
                path: self.path.clone(),
                reason: e.message().to_owned(),
            }),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(FileData::default()),
            Err(e) => Err(io_error(&self.path, &e)),
        }
    }

    fn write(&self, data: &FileData) -> Result<(), StoreError> {
        let text = toml::to_string(data).map_err(|e| StoreError::Invalid {
            path: self.path.clone(),
            reason: e.to_string(),
        })?;
        mode::write(&self.path, text.as_bytes())
    }

    fn change(
        &self,
        profile: &str,
        edit: impl FnOnce(&mut ProfileData),
    ) -> Result<(), StoreError> {
        let mut data = self.read()?;
        edit(data.profiles.entry(profile.to_owned()).or_default());
        self.write(&data)
    }
}

impl CredentialStore for FileStore {
    fn load(&self, profile: &str) -> Result<Option<StoredCredentials>, StoreError> {
        Ok(self
            .read()?
            .profiles
            .remove(profile)
            .and_then(|p| p.oauth)
            .map(|o| StoredCredentials {
                client_id: o.client_id,
                access_token: SecretValue::new(o.access_token),
                refresh_token: o.refresh_token.map(SecretValue::new),
                expires_at: o.expires_at,
                subject: o.subject,
            }))
    }

    fn save(&self, profile: &str, creds: &StoredCredentials) -> Result<(), StoreError> {
        self.change(profile, |p| {
            p.oauth = Some(OAuthData {
                client_id: creds.client_id.clone(),
                access_token: creds.access_token.expose().to_owned(),
                refresh_token: creds.refresh_token.as_ref().map(|t| t.expose().to_owned()),
                expires_at: creds.expires_at,
                subject: creds.subject.clone(),
            });
        })
    }

    fn delete(&self, profile: &str) -> Result<(), StoreError> {
        self.change(profile, |p| p.oauth = None)
    }

    fn load_key(&self, profile: &str, name: &str) -> Result<Option<SavedKey>, StoreError> {
        Ok(self.read()?.profiles.remove(profile).and_then(|mut p| {
            let secret = p.keys.remove(name)?;
            Some(SavedKey {
                secret: SecretValue::new(secret),
                expires_at: p.key_expiry.remove(name),
            })
        }))
    }

    fn save_key(&self, profile: &str, name: &str, key: &SavedKey) -> Result<(), StoreError> {
        self.change(profile, |p| {
            p.keys.insert(name.to_owned(), key.secret.expose().to_owned());
            match key.expires_at {
                Some(at) => p.key_expiry.insert(name.to_owned(), at),
                None => p.key_expiry.remove(name),
            };
        })
    }
}
