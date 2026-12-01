//! The FIPS build's decryption of a PKCS#8 `ENCRYPTED PRIVATE KEY`: `pkcs8` reads the PBES2 parameters, and
//! rust-openssl over AWS-LC FIPS runs PBKDF2 and AES-CBC in the FIPS module. Keys the module would not decrypt as an
//! approved service are refused: des-ede3-cbc, scrypt, and PBKDF2 below the module's approved minimums

use openssl::{hash::MessageDigest, pkcs5::pbkdf2_hmac, symm::Cipher};
use pkcs8::{
    EncryptedPrivateKeyInfo, SecretDocument,
    der::zeroize::Zeroizing,
    pkcs5::{
        self,
        pbes2::{EncryptionScheme, Pbkdf2Prf},
    },
};

use crate::KeyError;

/// The PBKDF2 inputs below which AWS-LC's FIPS module runs it as a non-approved service (SP 800-132)
const MIN_SALT_BYTES: usize = 16;
const MIN_ITERATIONS: u32 = 1000;
const MIN_PASSWORD_BYTES: usize = 14;

pub(crate) fn decrypt(der: &[u8], password: &str) -> Result<SecretDocument, KeyError> {
    let refused = |error: pkcs5::Error| KeyError::Decrypt(error.into());
    let unsupported = |oid| refused(pkcs5::Error::UnsupportedAlgorithm { oid });
    let info = EncryptedPrivateKeyInfo::try_from(der).map_err(KeyError::Decrypt)?;
    let params = info
        .encryption_algorithm
        .pbes2()
        .ok_or_else(|| refused(pkcs5::Error::NoPbes1CryptSupport))?;
    let (cipher, iv) = match params.encryption {
        EncryptionScheme::Aes128Cbc { iv } => (Cipher::aes_128_cbc(), iv),
        EncryptionScheme::Aes192Cbc { iv } => (Cipher::aes_192_cbc(), iv),
        EncryptionScheme::Aes256Cbc { iv } => (Cipher::aes_256_cbc(), iv),
        EncryptionScheme::DesEde3Cbc { .. } => return Err(KeyError::NotApproved("des-ede3-cbc")),
        other => return Err(unsupported(other.oid())),
    };
    let kdf = params.kdf.pbkdf2().ok_or(KeyError::NotApproved("scrypt"))?;
    // HMAC-SHA1 is refused with the error the default build's `pkcs5` returns for it
    let digest = match kdf.prf {
        Pbkdf2Prf::HmacWithSha224 => MessageDigest::sha224(),
        Pbkdf2Prf::HmacWithSha256 => MessageDigest::sha256(),
        Pbkdf2Prf::HmacWithSha384 => MessageDigest::sha384(),
        Pbkdf2Prf::HmacWithSha512 => MessageDigest::sha512(),
        other => return Err(unsupported(other.oid())),
    };
    if kdf.salt.len() < MIN_SALT_BYTES
        || kdf.iteration_count < MIN_ITERATIONS
        || password.len() < MIN_PASSWORD_BYTES
    {
        return Err(KeyError::WeakPbkdf2);
    }
    if kdf
        .key_length
        .is_some_and(|length| usize::from(length) != cipher.key_len())
    {
        return Err(refused(params.kdf.to_alg_params_invalid()));
    }
    let mut key = Zeroizing::new(vec![0; cipher.key_len()]);
    let iterations = kdf.iteration_count as usize;
    let plaintext = pbkdf2_hmac(password.as_bytes(), kdf.salt, iterations, digest, &mut key)
        .and_then(|()| openssl::symm::decrypt(cipher, &key, Some(iv), info.encrypted_data))
        // The error `pkcs5`'s own decrypt returns for a wrong ssl_password
        .map_err(|_| refused(pkcs5::Error::EncryptFailed))?;
    // From the `Vec`, as `pkcs8`'s own decrypt does, which requires the plaintext to be one DER SEQUENCE
    SecretDocument::try_from(plaintext).map_err(|error| KeyError::Decrypt(error.into()))
}
