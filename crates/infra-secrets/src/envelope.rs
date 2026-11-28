//! Envelope encryption of credential records (§8.13, D17).
//!
//! Every AES-256-GCM output is `nonce (12 random bytes) || ciphertext || tag`. A record's
//! plaintext is sealed under its own random DEK with the caller's associated data; the DEK
//! is wrapped by the KEK with associated data `litellm-dek-v1|<kek_id>`, so a wrapped DEK
//! relabelled with another KEK id never opens.

use aes_gcm::aead::rand_core::RngCore;
use aes_gcm::aead::{Aead, AeadCore, KeyInit, OsRng, Payload};
use aes_gcm::{Aes256Gcm, Key, Nonce};
use litellm_ports::secrets::{Envelope, EnvelopeError, KekId, SealedDek, SealedRecord};
use zeroize::Zeroizing;

use crate::keyring::{KEY_LEN, KeyRing};

const NONCE_LEN: usize = 12;
const DEK_AAD_PREFIX: &str = "litellm-dek-v1|";
const ROW_KEY_AAD_PREFIX: &[u8] = b"litellm-row-key-v1|";

/// A plaintext AES-256 data key, zeroized on drop and never rendered.
pub struct DataKey(Zeroizing<[u8; KEY_LEN]>);

impl std::fmt::Debug for DataKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DataKey(<redacted>)")
    }
}

fn random_dek() -> Zeroizing<[u8; KEY_LEN]> {
    let mut dek = Zeroizing::new([0u8; KEY_LEN]);
    OsRng.fill_bytes(dek.as_mut_slice());
    dek
}

fn dek_aad(kek: &KekId) -> Vec<u8> {
    format!("{DEK_AAD_PREFIX}{}", kek.0).into_bytes()
}

fn row_key_aad(aad: &[u8]) -> Vec<u8> {
    [ROW_KEY_AAD_PREFIX, aad].concat()
}

/// `nonce || AES-256-GCM(key, nonce, msg, aad)` with a fresh random nonce.
pub(crate) fn seal_with(
    key: &[u8; KEY_LEN],
    aad: &[u8],
    msg: &[u8],
) -> Result<Vec<u8>, EnvelopeError> {
    let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(key));
    let nonce = Aes256Gcm::generate_nonce(&mut OsRng);
    let sealed = cipher
        .encrypt(&nonce, Payload { msg, aad })
        .map_err(|_| EnvelopeError::Decrypt)?;
    let mut out = Vec::with_capacity(NONCE_LEN + sealed.len());
    out.extend_from_slice(&nonce);
    out.extend_from_slice(&sealed);
    Ok(out)
}

/// Inverse of [`seal_with`]; any authentication failure or truncated input is `Decrypt`.
pub(crate) fn open_with(
    key: &[u8; KEY_LEN],
    aad: &[u8],
    sealed: &[u8],
) -> Result<Zeroizing<Vec<u8>>, EnvelopeError> {
    let (nonce, body) = sealed
        .split_at_checked(NONCE_LEN)
        .ok_or(EnvelopeError::Decrypt)?;
    let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(key));
    cipher
        .decrypt(Nonce::from_slice(nonce), Payload { msg: body, aad })
        .map(Zeroizing::new)
        .map_err(|_| EnvelopeError::Decrypt)
}

impl KeyRing {
    /// The DEK wrapped by `kek`, checked to be an AES-256 key.
    fn unwrap_dek(
        &self,
        kek: &KekId,
        wrapped_dek: &[u8],
    ) -> Result<Zeroizing<[u8; KEY_LEN]>, EnvelopeError> {
        let opened = open_with(self.kek(kek)?, &dek_aad(kek), wrapped_dek)?;
        let mut dek = Zeroizing::new([0u8; KEY_LEN]);
        if opened.len() != KEY_LEN {
            return Err(EnvelopeError::Decrypt);
        }
        dek.copy_from_slice(&opened);
        Ok(dek)
    }

    fn wrap_dek(&self, kek: &KekId, dek: &[u8; KEY_LEN]) -> Result<Vec<u8>, EnvelopeError> {
        seal_with(self.kek(kek)?, &dek_aad(kek), dek)
    }
}

impl Envelope for KeyRing {
    type DataKey = DataKey;

    fn seal(
        &self,
        kek: &KekId,
        aad: &[u8],
        plaintext: &[u8],
    ) -> Result<SealedRecord, EnvelopeError> {
        // Resolve the KEK before generating anything, so an unknown id fails first.
        self.kek(kek)?;
        let dek = random_dek();
        let ciphertext = seal_with(&dek, aad, plaintext)?;
        let wrapped_dek = self.wrap_dek(kek, &dek)?;
        Ok(SealedRecord {
            kek_id: kek.clone(),
            wrapped_dek,
            ciphertext,
        })
    }

    fn open(&self, rec: &SealedRecord, aad: &[u8]) -> Result<Zeroizing<Vec<u8>>, EnvelopeError> {
        let dek = self.unwrap_dek(&rec.kek_id, &rec.wrapped_dek)?;
        open_with(&dek, aad, &rec.ciphertext)
    }

    fn rewrap(
        &self,
        from: &KekId,
        wrapped_dek: &[u8],
        to: &KekId,
    ) -> Result<Vec<u8>, EnvelopeError> {
        self.kek(to)?;
        let dek = self.unwrap_dek(from, wrapped_dek)?;
        self.wrap_dek(to, &dek)
    }

    fn new_wrapped_data_key(&self, kek: &KekId) -> Result<SealedDek, EnvelopeError> {
        self.kek(kek)?;
        let dek = random_dek();
        Ok(SealedDek {
            kek_id: kek.clone(),
            wrapped_dek: self.wrap_dek(kek, &dek)?,
        })
    }

    fn unwrap_data_key(&self, kek: &KekId, wrapped_dek: &[u8]) -> Result<DataKey, EnvelopeError> {
        self.unwrap_dek(kek, wrapped_dek).map(DataKey)
    }

    fn seal_with_data_key(
        &self,
        dek: &DataKey,
        aad: &[u8],
        plaintext: &[u8],
    ) -> Result<Vec<u8>, EnvelopeError> {
        seal_with(&dek.0, aad, plaintext)
    }

    fn open_with_data_key(
        &self,
        dek: &DataKey,
        aad: &[u8],
        sealed: &[u8],
    ) -> Result<Zeroizing<Vec<u8>>, EnvelopeError> {
        open_with(&dek.0, aad, sealed)
    }

    fn new_row_key(
        &self,
        parent: &DataKey,
        aad: &[u8],
    ) -> Result<(DataKey, Vec<u8>), EnvelopeError> {
        let row = random_dek();
        let wrapped = seal_with(&parent.0, &row_key_aad(aad), row.as_slice())?;
        Ok((DataKey(row), wrapped))
    }

    fn unwrap_row_key(
        &self,
        parent: &DataKey,
        aad: &[u8],
        wrapped: &[u8],
    ) -> Result<DataKey, EnvelopeError> {
        let opened = open_with(&parent.0, &row_key_aad(aad), wrapped)?;
        let mut row = Zeroizing::new([0u8; KEY_LEN]);
        if opened.len() != KEY_LEN {
            return Err(EnvelopeError::Decrypt);
        }
        row.copy_from_slice(&opened);
        Ok(DataKey(row))
    }
}
