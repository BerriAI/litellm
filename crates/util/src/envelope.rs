//! One-use secret envelope: a random AES-256-GCM key encrypts the secrets, the key is wrapped to
//! the receiver's RSA public key (OAEP, SHA-256). The associated data names what the envelope is
//! for, so an envelope cannot be replayed for another instance.

use aes_gcm::aead::rand_core::RngCore;
use aes_gcm::aead::{Aead, KeyInit, OsRng, Payload};
use aes_gcm::{Aes256Gcm, Nonce};
use rsa::pkcs8::DecodePrivateKey;
use rsa::pkcs8::DecodePublicKey;
use rsa::traits::PublicKeyParts;
use rsa::{Oaep, RsaPrivateKey, RsaPublicKey};
use sha2::Sha256;
use zeroize::Zeroizing;

use crate::secret::SecretValue;

pub const MAX_ENVELOPE_BYTES: usize = 256 * 1024;
const MIN_RSA_BITS: usize = 2048;
const NONCE_LEN: usize = 12;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum EnvelopeError {
    #[error("the envelope key is not a usable RSA key")]
    BadKey,
    #[error("the envelope is malformed")]
    Malformed,
    #[error("the envelope does not open")]
    Rejected,
    #[error("the envelope is too large")]
    TooLarge,
}

pub struct EnvelopeKey(RsaPrivateKey);

impl std::fmt::Debug for EnvelopeKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("EnvelopeKey(..)")
    }
}

impl EnvelopeKey {
    pub fn from_pem(pem: &str) -> Result<EnvelopeKey, EnvelopeError> {
        let key = RsaPrivateKey::from_pkcs8_pem(pem).map_err(|_| EnvelopeError::BadKey)?;
        if key.n().bits() < MIN_RSA_BITS {
            return Err(EnvelopeError::BadKey);
        }
        Ok(EnvelopeKey(key))
    }
}

pub struct Opened {
    pub nonce: [u8; NONCE_LEN],
    pub entries: Vec<(String, SecretValue)>,
}

pub fn seal(
    public_key_pem: &str,
    aad: &[u8],
    entries: &[(String, SecretValue)],
) -> Result<Vec<u8>, EnvelopeError> {
    let public =
        RsaPublicKey::from_public_key_pem(public_key_pem).map_err(|_| EnvelopeError::BadKey)?;
    if public.n().bits() < MIN_RSA_BITS {
        return Err(EnvelopeError::BadKey);
    }
    let plain: Zeroizing<Vec<u8>> = Zeroizing::new(
        serde_json::to_vec(
            &entries
                .iter()
                .map(|(name, value)| [name.as_str(), value.expose()])
                .collect::<Vec<_>>(),
        )
        .map_err(|_| EnvelopeError::Malformed)?,
    );
    let mut data_key = Zeroizing::new([0u8; 32]);
    OsRng.fill_bytes(data_key.as_mut_slice());
    let mut nonce = [0u8; NONCE_LEN];
    OsRng.fill_bytes(&mut nonce);
    let wrapped = public
        .encrypt(&mut OsRng, Oaep::new::<Sha256>(), data_key.as_slice())
        .map_err(|_| EnvelopeError::BadKey)?;
    let cipher =
        Aes256Gcm::new_from_slice(data_key.as_slice()).map_err(|_| EnvelopeError::BadKey)?;
    let ciphertext = cipher
        .encrypt(
            Nonce::from_slice(&nonce),
            Payload {
                msg: plain.as_slice(),
                aad,
            },
        )
        .map_err(|_| EnvelopeError::Rejected)?;
    let wrapped_len = u16::try_from(wrapped.len()).map_err(|_| EnvelopeError::TooLarge)?;
    let mut out = Vec::with_capacity(2 + wrapped.len() + NONCE_LEN + ciphertext.len());
    out.extend_from_slice(&wrapped_len.to_be_bytes());
    out.extend_from_slice(&wrapped);
    out.extend_from_slice(&nonce);
    out.extend_from_slice(&ciphertext);
    if out.len() > MAX_ENVELOPE_BYTES {
        return Err(EnvelopeError::TooLarge);
    }
    Ok(out)
}

pub fn open(key: &EnvelopeKey, aad: &[u8], sealed: &[u8]) -> Result<Opened, EnvelopeError> {
    if sealed.len() > MAX_ENVELOPE_BYTES {
        return Err(EnvelopeError::TooLarge);
    }
    let (len_bytes, rest) = sealed.split_at_checked(2).ok_or(EnvelopeError::Malformed)?;
    let wrapped_len = usize::from(u16::from_be_bytes(
        <[u8; 2]>::try_from(len_bytes).map_err(|_| EnvelopeError::Malformed)?,
    ));
    let (wrapped, rest) = rest
        .split_at_checked(wrapped_len)
        .ok_or(EnvelopeError::Malformed)?;
    let (nonce_bytes, ciphertext) = rest
        .split_at_checked(NONCE_LEN)
        .ok_or(EnvelopeError::Malformed)?;
    let nonce = <[u8; NONCE_LEN]>::try_from(nonce_bytes).map_err(|_| EnvelopeError::Malformed)?;
    let data_key = Zeroizing::new(
        key.0
            .decrypt(Oaep::new::<Sha256>(), wrapped)
            .map_err(|_| EnvelopeError::Rejected)?,
    );
    let cipher =
        Aes256Gcm::new_from_slice(data_key.as_slice()).map_err(|_| EnvelopeError::Rejected)?;
    let plain = Zeroizing::new(
        cipher
            .decrypt(
                Nonce::from_slice(&nonce),
                Payload {
                    msg: ciphertext,
                    aad,
                },
            )
            .map_err(|_| EnvelopeError::Rejected)?,
    );
    let pairs: Vec<[String; 2]> =
        serde_json::from_slice(&plain).map_err(|_| EnvelopeError::Malformed)?;
    let entries = pairs
        .into_iter()
        .map(|[name, value]| (name, SecretValue::new(value)))
        .collect();
    Ok(Opened { nonce, entries })
}
