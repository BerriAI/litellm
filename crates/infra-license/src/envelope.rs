use ed25519_dalek::Signature;
use jiff::Timestamp;
use litellm_domain::license::document::{DocError, KeyPurpose, parse_envelope, signing_input};
use litellm_ports::license::LicenseRejection;
use serde::Deserialize;

use crate::keys::TrustedKeys;

/// Payload bytes whose signature and signing window have been verified.
pub(crate) struct SignedPayload {
    pub(crate) key_id: String,
    pub(crate) payload: Vec<u8>,
}

#[derive(Deserialize)]
struct IssuedAt {
    issued_at: Timestamp,
}

/// Plan D32 order: envelope, format and key purpose, key lookup, `verify_strict`, then the
/// signing window. Nothing in the payload is read before the signature verifies.
pub(crate) fn open(
    keys: &TrustedKeys,
    bytes: &[u8],
    expected: KeyPurpose,
) -> Result<SignedPayload, LicenseRejection> {
    let envelope = parse_envelope(bytes).map_err(LicenseRejection::Envelope)?;
    if KeyPurpose::from_format(&envelope.format) != Some(expected) {
        return Err(LicenseRejection::WrongPurpose);
    }
    let key = keys.lookup(&envelope.key_id)?;
    if key.purpose != expected {
        return Err(LicenseRejection::WrongPurpose);
    }
    let Some(verifying_key) = key.verifying_key() else {
        tracing::error!(key_id = %envelope.key_id, "trusted license key is not a valid prime-order point");
        return Err(LicenseRejection::UnknownKey);
    };
    verifying_key
        .verify_strict(
            &signing_input(expected.format(), &envelope.payload),
            &Signature::from_bytes(&envelope.signature),
        )
        .map_err(|_| LicenseRejection::BadSignature)?;
    let issued: IssuedAt = serde_json::from_slice(&envelope.payload)
        .map_err(|e| LicenseRejection::Payload(DocError::Json(e.to_string())))?;
    if !key.window_contains(issued.issued_at) {
        return Err(LicenseRejection::OutsideSigningWindow);
    }
    Ok(SignedPayload {
        key_id: envelope.key_id,
        payload: envelope.payload,
    })
}
