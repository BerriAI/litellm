//! Test-only Ed25519 license keys from `fixtures/license/test_keys.toml` (plan D8): the
//! production binary never contains them; tests inject them through `TrustedKeys::new`.

use std::borrow::Cow;

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use ed25519_dalek::{Signer, SigningKey};
use jiff::Timestamp;
use litellm_domain::license::document::{KeyPurpose, signing_input};
use litellm_infra_license::{TrustedKey, TrustedKeys};
use litellm_license_signer::{Ed25519Signer, SignError};
use serde::Deserialize;

use crate::{SupportError, fixture_path};

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum PurposeName {
    License,
    Srl,
}

#[derive(Deserialize)]
struct KeyEntry {
    key_id: String,
    purpose: PurposeName,
    seed: String,
    window_from: Timestamp,
    window_until: Option<Timestamp>,
    #[serde(default)]
    revoked: bool,
}

#[derive(Deserialize)]
struct KeyFile {
    key: Vec<KeyEntry>,
}

/// One fixture key with its decoded seed.
pub struct TestKey {
    pub key_id: String,
    pub purpose: KeyPurpose,
    pub signing_key: SigningKey,
    pub window_from: Timestamp,
    pub window_until: Option<Timestamp>,
    pub revoked: bool,
}

/// The fixture keys: `lic-test-a`, `lic-test-b` (license), `srl-test-a` (srl) and
/// `lic-test-revoked` (license, listed as revoked by [`TestKeys::trusted`]).
pub struct TestKeys {
    keys: Vec<TestKey>,
}

impl TestKeys {
    pub fn load() -> Result<TestKeys, SupportError> {
        let text = std::fs::read_to_string(fixture_path("license/test_keys.toml"))?;
        let file: KeyFile = toml::from_str(&text)
            .map_err(|e| SupportError::Fixture(format!("test_keys.toml: {e}")))?;
        let keys = file
            .key
            .into_iter()
            .map(TestKey::try_from)
            .collect::<Result<_, _>>()?;
        Ok(TestKeys { keys })
    }

    pub fn key(&self, key_id: &str) -> Result<&TestKey, SupportError> {
        self.keys
            .iter()
            .find(|k| k.key_id == key_id)
            .ok_or_else(|| SupportError::Fixture(format!("no test key `{key_id}`")))
    }

    pub fn signing_key(&self, key_id: &str) -> Result<SigningKey, SupportError> {
        Ok(self.key(key_id)?.signing_key.clone())
    }

    /// Every fixture key as trusted, with the `revoked = true` ones listed as revoked.
    pub fn trusted(&self) -> Result<TrustedKeys, SupportError> {
        let keys = self.keys.iter().map(TestKey::trusted_key).collect();
        let revoked = self
            .keys
            .iter()
            .filter(|k| k.revoked)
            .map(|k| k.key_id.clone())
            .collect();
        TrustedKeys::new(keys, revoked).map_err(|e| SupportError::Fixture(e.to_string()))
    }

    /// Envelope JSON for `payload` signed by `key_id` over `signing_input(format, payload)`.
    pub fn sign_envelope(
        &self,
        format: &str,
        key_id: &str,
        payload: &[u8],
    ) -> Result<Vec<u8>, SupportError> {
        let signature = self
            .key(key_id)?
            .signing_key
            .sign(&signing_input(format, payload))
            .to_bytes();
        Ok(envelope_json(format, key_id, payload, &signature))
    }
}

impl TestKey {
    /// A signer over this key, claiming the key's fixture purpose.
    pub fn signer(&self) -> TestSigner {
        TestSigner {
            key_id: self.key_id.clone(),
            purpose: self.purpose,
            signing_key: self.signing_key.clone(),
        }
    }

    pub fn trusted_key(&self) -> TrustedKey {
        TrustedKey {
            key_id: Cow::Owned(self.key_id.clone()),
            purpose: self.purpose,
            public_key: self.signing_key.verifying_key().to_bytes(),
            window_from: self.window_from,
            window_until: self.window_until,
        }
    }
}

impl TryFrom<KeyEntry> for TestKey {
    type Error = SupportError;

    fn try_from(entry: KeyEntry) -> Result<TestKey, SupportError> {
        let seed = hex::decode(&entry.seed)
            .ok()
            .and_then(|bytes| <[u8; 32]>::try_from(bytes).ok())
            .ok_or_else(|| {
                SupportError::Fixture(format!("{}: seed is not 32 hex bytes", entry.key_id))
            })?;
        Ok(TestKey {
            purpose: match entry.purpose {
                PurposeName::License => KeyPurpose::License,
                PurposeName::Srl => KeyPurpose::Srl,
            },
            signing_key: SigningKey::from_bytes(&seed),
            key_id: entry.key_id,
            window_from: entry.window_from,
            window_until: entry.window_until,
            revoked: entry.revoked,
        })
    }
}

/// Envelope JSON with the given fields, base64url-encoded without padding.
pub fn envelope_json(format: &str, key_id: &str, payload: &[u8], signature: &[u8]) -> Vec<u8> {
    serde_json::json!({
        "format": format,
        "key_id": key_id,
        "payload": URL_SAFE_NO_PAD.encode(payload),
        "signature": URL_SAFE_NO_PAD.encode(signature),
    })
    .to_string()
    .into_bytes()
}

/// The test-suite implementation of the signer trait over a fixture seed (plan D9): test code
/// only, production signs through `Pkcs11Signer`. Fields are public so a test can make the
/// signer claim a purpose its key does not have.
pub struct TestSigner {
    pub key_id: String,
    pub purpose: KeyPurpose,
    pub signing_key: SigningKey,
}

impl Ed25519Signer for TestSigner {
    fn key_id(&self) -> &str {
        &self.key_id
    }

    fn purpose(&self) -> KeyPurpose {
        self.purpose
    }

    fn public_key(&self) -> [u8; 32] {
        self.signing_key.verifying_key().to_bytes()
    }

    fn sign(&self, message: &[u8]) -> Result<[u8; 64], SignError> {
        Ok(self.signing_key.sign(message).to_bytes())
    }
}
