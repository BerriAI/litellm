//! The FIPS build's decryption of a PKCS#8 `ENCRYPTED PRIVATE KEY` with rust-openssl over AWS-LC FIPS: AWS-LC runs
//! PBKDF2 and the cipher in the FIPS module and decides which PBES2 schemes it reads. Keys AWS-LC would decrypt outside
//! the module, or as a service the module does not approve, never reach it: keys `pkcs8` fails to parse, among them
//! the PKCS#12 schemes and PBES2 with rc2-cbc, PBES2 with des-ede3-cbc, and PBKDF2 below the module's approved minimums

use openssl::pkey::PKey;
use pkcs8::{EncryptedPrivateKeyInfo, SecretDocument, pkcs5::pbes2};

use crate::KeyError;

/// The PBKDF2 inputs below which AWS-LC's FIPS module runs it as a non-approved service (SP 800-132)
const MIN_SALT_BYTES: usize = 16;
const MIN_ITERATIONS: u32 = 1000;
const MIN_PASSWORD_BYTES: usize = 14;

pub(crate) fn decrypt(der: &[u8], password: &str) -> Result<SecretDocument, KeyError> {
    let info = EncryptedPrivateKeyInfo::try_from(der).map_err(KeyError::Decrypt)?;
    if let Some(pbes2::Parameters { kdf, encryption }) = info.encryption_algorithm.pbes2() {
        if let pbes2::EncryptionScheme::DesEde3Cbc { .. } = encryption {
            return Err(KeyError::TripleDes);
        }
        if let Some(params) = kdf.pbkdf2()
            && (params.salt.len() < MIN_SALT_BYTES
                || params.iteration_count < MIN_ITERATIONS
                || password.len() < MIN_PASSWORD_BYTES)
        {
            return Err(KeyError::WeakPbkdf2);
        }
    }
    if password.contains('\0') {
        return Err(KeyError::FipsDecrypt(
            "ssl_password contains a NUL byte".to_owned(),
        ));
    }
    let plaintext = PKey::private_key_from_pkcs8_passphrase(der, password.as_bytes())
        .and_then(|key| key.private_key_to_pkcs8())
        .map_err(|stack| {
            let reason = stack.errors().first().and_then(|error| error.reason());
            KeyError::FipsDecrypt(reason.unwrap_or("no reason given").to_owned())
        })?;
    SecretDocument::try_from(plaintext.as_slice()).map_err(|error| KeyError::Decrypt(error.into()))
}
