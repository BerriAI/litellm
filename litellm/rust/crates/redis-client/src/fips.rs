//! The FIPS build's decryption of a PKCS#8 `ENCRYPTED PRIVATE KEY`: `pkcs8` reads the PBES2 parameters, and
//! aws-lc-rs runs PBKDF2 and AES-CBC in the AWS-LC FIPS module. Keys the module would not decrypt as an approved
//! service are refused: des-ede3-cbc, scrypt, and PBKDF2 below the module's approved minimums. HMAC-SHA224 PRF keys
//! are refused too, because aws-lc-rs has no PBKDF2 with HMAC-SHA224.
//!
//! We looked for a library call that decrypts the whole key in the module and found no better option. aws-lc-rs
//! has no API for encrypted PKCS#8 keys. AWS-LC's own `PKCS8_parse_encrypted_private_key` is reachable only through
//! `unsafe` FFI, and its decoder accepts only an HMAC-SHA1 or HMAC-SHA256 PRF. rust-openssl built on AWS-LC needs
//! the aws-lc-rs 1.19 bump and adds the `openssl` crates. This file only maps the key's parameters onto aws-lc-rs
//! calls and runs no crypto of its own.

use std::num::NonZeroU32;

use aws_lc_rs::{
    cipher::{
        AES_128, AES_192, AES_256, DecryptionContext, PaddedBlockDecryptingKey, UnboundCipherKey,
    },
    iv::FixedLength,
    pbkdf2,
};
use pkcs8::{
    EncryptedPrivateKeyInfo, SecretDocument,
    der::{Reader, SliceReader, Tag, zeroize::Zeroizing},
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
    // The default build's `pkcs5` checks the key length first, so a key both builds refuse gets its error
    let key_size = params.encryption.key_size();
    if params
        .kdf
        .key_length()
        .is_some_and(|length| usize::from(length) != key_size)
    {
        return Err(refused(params.kdf.to_alg_params_invalid()));
    }
    let kdf = params.kdf.pbkdf2().ok_or(KeyError::NotApproved("scrypt"))?;
    // HMAC-SHA1 is refused with the error the default build's `pkcs5` returns for it, before the cipher is looked at
    let prf = match kdf.prf {
        Pbkdf2Prf::HmacWithSha224 => return Err(KeyError::NotApproved("hmacWithSHA224")),
        Pbkdf2Prf::HmacWithSha256 => pbkdf2::PBKDF2_HMAC_SHA256,
        Pbkdf2Prf::HmacWithSha384 => pbkdf2::PBKDF2_HMAC_SHA384,
        Pbkdf2Prf::HmacWithSha512 => pbkdf2::PBKDF2_HMAC_SHA512,
        other => return Err(unsupported(other.oid())),
    };
    let (cipher, iv) = match params.encryption {
        EncryptionScheme::Aes128Cbc { iv } => (&AES_128, iv),
        EncryptionScheme::Aes192Cbc { iv } => (&AES_192, iv),
        EncryptionScheme::Aes256Cbc { iv } => (&AES_256, iv),
        EncryptionScheme::DesEde3Cbc { .. } => return Err(KeyError::NotApproved("des-ede3-cbc")),
        other => return Err(unsupported(other.oid())),
    };
    if kdf.salt.len() < MIN_SALT_BYTES || password.len() < MIN_PASSWORD_BYTES {
        return Err(KeyError::WeakPbkdf2);
    }
    let iterations = NonZeroU32::new(kdf.iteration_count)
        .filter(|count| count.get() >= MIN_ITERATIONS)
        .ok_or(KeyError::WeakPbkdf2)?;
    let mut key = Zeroizing::new(vec![0; key_size]);
    pbkdf2::derive(prf, iterations, kdf.salt, password.as_bytes(), &mut key);
    let decrypting = UnboundCipherKey::new(cipher, &key)
        .and_then(PaddedBlockDecryptingKey::cbc_pkcs7)
        .map_err(|_| refused(params.encryption.to_alg_params_invalid()))?;
    let mut buffer = Zeroizing::new(info.encrypted_data.to_vec());
    let plaintext: &[u8] = decrypting
        .decrypt(&mut buffer, DecryptionContext::Iv128(FixedLength::from(iv)))
        // The error `pkcs5`'s own decrypt returns for a wrong ssl_password
        .map_err(|_| refused(pkcs5::Error::EncryptFailed))?;
    // `pkcs8`'s own decrypt builds the document from a `Vec`, which requires one DER SEQUENCE and nothing after it.
    // Checking both on the slice keeps the plaintext in the zeroized buffer when it is refused
    SliceReader::new(plaintext)
        .and_then(|mut reader| {
            reader.peek_header()?.tag.assert_eq(Tag::Sequence)?;
            reader.tlv_bytes()?;
            reader.finish(())
        })
        .and_then(|()| SecretDocument::try_from(plaintext))
        .map_err(|error| KeyError::Decrypt(error.into()))
}
