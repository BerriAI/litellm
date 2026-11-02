//! Signature verification of license and revocation-list envelopes (§8.17.3, §8.17.8).

use litellm_domain::license::document::{DocError, ParsedLicense, ParsedSrl};

/// A license whose envelope verified against a trusted license key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedLicense {
    pub key_id: String,
    /// sha256 over the exact envelope bytes that were verified.
    pub envelope_sha256: [u8; 32],
    pub parsed: ParsedLicense,
}

/// A revocation list whose envelope verified against a trusted SRL key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedSrl {
    pub key_id: String,
    pub parsed: ParsedSrl,
}

/// Why an envelope was rejected, in verification order (plan D32).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum LicenseRejection {
    #[error("malformed envelope: {0}")]
    Envelope(DocError),
    #[error("unknown signing key")]
    UnknownKey,
    #[error("signing key is revoked")]
    RevokedKey,
    #[error("document format or signing key purpose does not match the document kind")]
    WrongPurpose,
    #[error("signature does not verify")]
    BadSignature,
    #[error("issued_at is outside the signing key's window")]
    OutsideSigningWindow,
    #[error("invalid payload: {0}")]
    Payload(DocError),
}

/// Verifies signed envelopes. Pure CPU work, hence synchronous.
pub trait LicenseVerifier: Send + Sync {
    fn verify_license(&self, envelope: &[u8]) -> Result<VerifiedLicense, LicenseRejection>;
    fn verify_srl(&self, envelope: &[u8]) -> Result<VerifiedSrl, LicenseRejection>;
}
