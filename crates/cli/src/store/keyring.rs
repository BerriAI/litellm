//! Credentials in the operating system's keyring, with the 0600 file store behind it.
//!
//! The keyring is reached through [`SecretBackend`], so the fallback can be tested with a backend
//! that is unavailable. When the keyring cannot be used (no store, no access, a platform
//! failure) the file store takes over and one notice says so.

use std::cell::Cell;

use litellm_util::secret::SecretValue;
use serde::{Deserialize, Serialize};

use super::{CredentialStore, FileStore, SavedKey, StoreError, StoredCredentials};

const SERVICE: &str = "litellm-cli";

#[derive(Debug)]
pub enum BackendError {
    /// The keyring cannot be used here: the caller falls back to the file store.
    Unavailable,
    Other(String),
}

/// One secret text per account name.
pub trait SecretBackend {
    fn get(&self, account: &str) -> Result<Option<String>, BackendError>;
    fn set(&self, account: &str, value: &str) -> Result<(), BackendError>;
    fn delete(&self, account: &str) -> Result<(), BackendError>;
}

#[cfg(any(target_os = "macos", windows))]
pub struct OsKeyring;

#[cfg(any(target_os = "macos", windows))]
mod os {
    use keyring::v1::{Entry, Error};

    use super::{BackendError, OsKeyring, SERVICE, SecretBackend};

    fn classify(error: Error) -> BackendError {
        match error {
            Error::NoStorageAccess(_)
            | Error::NoDefaultStore
            | Error::PlatformFailure(_)
            | Error::NotSupportedByStore(_)
            | Error::Invalid(_, _) => BackendError::Unavailable,
            other => BackendError::Other(other.to_string()),
        }
    }

    impl SecretBackend for OsKeyring {
        fn get(&self, account: &str) -> Result<Option<String>, BackendError> {
            match Entry::new(SERVICE, account).and_then(|entry| entry.get_password()) {
                Ok(value) => Ok(Some(value)),
                Err(Error::NoEntry) => Ok(None),
                Err(error) => Err(classify(error)),
            }
        }

        fn set(&self, account: &str, value: &str) -> Result<(), BackendError> {
            Entry::new(SERVICE, account)
                .and_then(|entry| entry.set_password(value))
                .map_err(classify)
        }

        fn delete(&self, account: &str) -> Result<(), BackendError> {
            match Entry::new(SERVICE, account).and_then(|entry| entry.delete_credential()) {
                Ok(()) | Err(Error::NoEntry) => Ok(()),
                Err(error) => Err(classify(error)),
            }
        }
    }
}

#[derive(Serialize, Deserialize)]
struct OAuthText {
    client_id: String,
    access_token: String,
    #[serde(default)]
    refresh_token: Option<String>,
    expires_at: u64,
    subject: String,
}

#[derive(Serialize, Deserialize)]
struct KeyText {
    secret: String,
    #[serde(default)]
    expires_at: Option<u64>,
}

pub struct KeyringStore {
    backend: Box<dyn SecretBackend>,
    fallback: FileStore,
    notice: Box<dyn Fn(&str)>,
    noticed: Cell<bool>,
}

fn oauth_account(profile: &str) -> String {
    format!("{profile}:oauth")
}

fn key_account(profile: &str, name: &str) -> String {
    format!("{profile}:key:{name}")
}

impl KeyringStore {
    pub fn new(
        backend: Box<dyn SecretBackend>,
        fallback: FileStore,
        notice: Box<dyn Fn(&str)>,
    ) -> KeyringStore {
        KeyringStore {
            backend,
            fallback,
            notice,
            noticed: Cell::new(false),
        }
    }

    fn say_fallback(&self) {
        if !self.noticed.replace(true) {
            (self.notice)(&format!(
                "the system keyring is not available; credentials are kept in {} (mode 0600)",
                self.fallback.path().display()
            ));
        }
    }

    fn invalid(account: &str, reason: String) -> StoreError {
        StoreError::Invalid {
            path: account.into(),
            reason,
        }
    }

    /// The text under `account`: `Ok(None)` when there is none (so the file store is asked next),
    /// `Err(Unavailable)` reported once.
    fn read(&self, account: &str) -> Result<Option<String>, StoreError> {
        match self.backend.get(account) {
            Ok(found) => Ok(found),
            Err(BackendError::Unavailable) => {
                self.say_fallback();
                Ok(None)
            }
            Err(BackendError::Other(reason)) => Err(Self::invalid(account, reason)),
        }
    }

    /// Writes to the keyring; `Ok(false)` means it is unavailable and the caller writes the file.
    fn write(&self, account: &str, text: &str) -> Result<bool, StoreError> {
        match self.backend.set(account, text) {
            Ok(()) => Ok(true),
            Err(BackendError::Unavailable) => {
                self.say_fallback();
                Ok(false)
            }
            Err(BackendError::Other(reason)) => Err(Self::invalid(account, reason)),
        }
    }

    fn remove(&self, account: &str) -> Result<(), StoreError> {
        match self.backend.delete(account) {
            Ok(()) | Err(BackendError::Unavailable) => Ok(()),
            Err(BackendError::Other(reason)) => Err(Self::invalid(account, reason)),
        }
    }
}

impl CredentialStore for KeyringStore {
    fn load(&self, profile: &str) -> Result<Option<StoredCredentials>, StoreError> {
        let account = oauth_account(profile);
        let Some(text) = self.read(&account)? else {
            return self.fallback.load(profile);
        };
        let parsed: OAuthText =
            serde_json::from_str(&text).map_err(|e| Self::invalid(&account, e.to_string()))?;
        Ok(Some(StoredCredentials {
            client_id: parsed.client_id,
            access_token: SecretValue::new(parsed.access_token),
            refresh_token: parsed.refresh_token.map(SecretValue::new),
            expires_at: parsed.expires_at,
            subject: parsed.subject,
        }))
    }

    fn save(&self, profile: &str, creds: &StoredCredentials) -> Result<(), StoreError> {
        let account = oauth_account(profile);
        let text = serde_json::to_string(&OAuthText {
            client_id: creds.client_id.clone(),
            access_token: creds.access_token.expose().to_owned(),
            refresh_token: creds.refresh_token.as_ref().map(|t| t.expose().to_owned()),
            expires_at: creds.expires_at,
            subject: creds.subject.clone(),
        })
        .map_err(|e| Self::invalid(&account, e.to_string()))?;
        if self.write(&account, &text)? {
            // A copy left in the file by an earlier fallback would outlive a logout.
            self.fallback.delete(profile)
        } else {
            self.fallback.save(profile, creds)
        }
    }

    fn delete(&self, profile: &str) -> Result<(), StoreError> {
        self.remove(&oauth_account(profile))?;
        self.fallback.delete(profile)
    }

    fn load_key(&self, profile: &str, name: &str) -> Result<Option<SavedKey>, StoreError> {
        let account = key_account(profile, name);
        let Some(text) = self.read(&account)? else {
            return self.fallback.load_key(profile, name);
        };
        let parsed: KeyText =
            serde_json::from_str(&text).map_err(|e| Self::invalid(&account, e.to_string()))?;
        Ok(Some(SavedKey {
            secret: SecretValue::new(parsed.secret),
            expires_at: parsed.expires_at,
        }))
    }

    fn save_key(&self, profile: &str, name: &str, key: &SavedKey) -> Result<(), StoreError> {
        let account = key_account(profile, name);
        let text = serde_json::to_string(&KeyText {
            secret: key.secret.expose().to_owned(),
            expires_at: key.expires_at,
        })
        .map_err(|e| Self::invalid(&account, e.to_string()))?;
        if self.write(&account, &text)? {
            Ok(())
        } else {
            self.fallback.save_key(profile, name, key)
        }
    }
}

/// The store a command uses: the OS keyring (file store behind it) on macOS and Windows, the file
/// store elsewhere.
pub fn open(dir: &std::path::Path) -> Box<dyn CredentialStore> {
    let file = FileStore::new(dir);
    #[cfg(any(target_os = "macos", windows))]
    {
        Box::new(KeyringStore::new(
            Box::new(OsKeyring),
            file,
            Box::new(|text| eprintln!("litellm: {text}")),
        ))
    }
    #[cfg(not(any(target_os = "macos", windows)))]
    {
        Box::new(file)
    }
}
