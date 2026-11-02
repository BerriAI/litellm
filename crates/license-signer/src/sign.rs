use std::collections::BTreeMap;

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use litellm_domain::license::document::{
    DocError, KeyPurpose, parse_license_payload, parse_srl_payload, signing_input,
};
use litellm_infra_license::{Ed25519Verifier, KeySetError, TrustedKey, TrustedKeys};
use serde::Deserialize;

/// An Ed25519 key that signs documents of exactly one purpose. The private key never leaves
/// the implementation (an HSM in production, plan D9).
pub trait Ed25519Signer {
    fn key_id(&self) -> &str;
    fn purpose(&self) -> KeyPurpose;
    fn public_key(&self) -> [u8; 32];
    fn sign(&self, message: &[u8]) -> Result<[u8; 64], SignError>;
}

#[derive(Debug, thiserror::Error)]
pub enum SignError {
    #[error(
        "a {document:?} document needs a {document:?} key \
         (signer purpose {signer:?}, declared key purpose {declared:?})"
    )]
    WrongPurpose {
        signer: KeyPurpose,
        declared: KeyPurpose,
        document: KeyPurpose,
    },
    #[error("the signer's key id or public key differs from the declared trusted key")]
    KeyMismatch,
    #[error("invalid payload: {0}")]
    Payload(DocError),
    #[error("limits.{0} is null; omit the limit to grant it without bound")]
    NullLimit(String),
    #[error("the declared trusted key is invalid: {0}")]
    InvalidKey(KeySetError),
    #[error("the signed envelope does not verify: {0}")]
    SelfCheck(String),
    #[error("no single token labelled `{label}` (found {found})")]
    TokenLookup { label: String, found: usize },
    #[error("no single Ed25519 {class} labelled `{label}` (found {found})")]
    KeyLookup {
        class: &'static str,
        label: String,
        found: usize,
    },
    #[error("private key `{0}` is or was extractable, or is or was not sensitive")]
    ExportableKey(String),
    #[error("public key `{0}` is not a 32-byte Ed25519 point")]
    BadPublicKey(String),
    #[error("pkcs#11: {0}")]
    Device(String),
}

/// Signs a license payload, returning the envelope JSON (§8.17.3).
pub fn sign_license(
    payload_json: &[u8],
    signer: &dyn Ed25519Signer,
    key: &TrustedKey,
) -> Result<Vec<u8>, SignError> {
    sign_document(payload_json, signer, key, KeyPurpose::License)
}

/// Signs a revocation-list payload, returning the envelope JSON (§8.17.8).
pub fn sign_srl(
    payload_json: &[u8],
    signer: &dyn Ed25519Signer,
    key: &TrustedKey,
) -> Result<Vec<u8>, SignError> {
    sign_document(payload_json, signer, key, KeyPurpose::Srl)
}

/// Everything that can be refused is refused before the key is used; the envelope is then
/// verified with the same verifier the server runs, against `key` (the trusted-key entry the
/// release embeds), so nothing is emitted that a server trusting `key` would reject.
fn sign_document(
    payload: &[u8],
    signer: &dyn Ed25519Signer,
    key: &TrustedKey,
    document: KeyPurpose,
) -> Result<Vec<u8>, SignError> {
    if signer.purpose() != document || key.purpose != document {
        return Err(SignError::WrongPurpose {
            signer: signer.purpose(),
            declared: key.purpose,
            document,
        });
    }
    validate_payload(payload, document)?;
    if key.key_id.as_ref() != signer.key_id() || key.public_key != signer.public_key() {
        return Err(SignError::KeyMismatch);
    }
    let verifier = Ed25519Verifier::new(
        TrustedKeys::new(vec![key.clone()], Vec::new()).map_err(SignError::InvalidKey)?,
    );
    let signature = signer.sign(&signing_input(document.format(), payload))?;
    let envelope = envelope_json(document, signer.key_id(), payload, &signature);
    verifier
        .verify_document(&envelope, document)
        .map_err(|rejection| SignError::SelfCheck(rejection.to_string()))?;
    Ok(envelope)
}

#[derive(Deserialize)]
struct RawLimits {
    #[serde(default)]
    limits: BTreeMap<String, serde_json::Value>,
}

/// Plan E-T3-1: a null limit means "unlimited" to the verifier, so the signer never emits one;
/// an unlimited grant omits the key.
fn validate_payload(payload: &[u8], document: KeyPurpose) -> Result<(), SignError> {
    match document {
        KeyPurpose::Srl => parse_srl_payload(payload)
            .map(drop)
            .map_err(SignError::Payload),
        KeyPurpose::License => {
            parse_license_payload(payload).map_err(SignError::Payload)?;
            let raw: RawLimits = serde_json::from_slice(payload)
                .map_err(|e| SignError::Payload(DocError::Json(e.to_string())))?;
            match raw.limits.into_iter().find(|(_, value)| value.is_null()) {
                Some((name, _)) => Err(SignError::NullLimit(name)),
                None => Ok(()),
            }
        }
    }
}

fn envelope_json(document: KeyPurpose, key_id: &str, payload: &[u8], signature: &[u8]) -> Vec<u8> {
    serde_json::json!({
        "format": document.format(),
        "key_id": key_id,
        "payload": URL_SAFE_NO_PAD.encode(payload),
        "signature": URL_SAFE_NO_PAD.encode(signature),
    })
    .to_string()
    .into_bytes()
}
