use litellm_domain::license::document::{KeyPurpose, parse_license_payload, parse_srl_payload};
use litellm_ports::license::{LicenseRejection, LicenseVerifier, VerifiedLicense, VerifiedSrl};
use sha2::{Digest, Sha256};

use crate::envelope::open;
use crate::keys::TrustedKeys;

pub struct Ed25519Verifier {
    keys: TrustedKeys,
}

impl Ed25519Verifier {
    pub fn new(keys: TrustedKeys) -> Ed25519Verifier {
        Ed25519Verifier { keys }
    }

    /// Runs the full `verify_license` or `verify_srl` check for `purpose`, for callers outside
    /// the ports layer (the license signer's self-check).
    pub fn verify_document(
        &self,
        envelope: &[u8],
        purpose: KeyPurpose,
    ) -> Result<(), LicenseRejection> {
        match purpose {
            KeyPurpose::License => self.verify_license(envelope).map(drop),
            KeyPurpose::Srl => self.verify_srl(envelope).map(drop),
        }
    }
}

impl LicenseVerifier for Ed25519Verifier {
    fn verify_license(&self, envelope: &[u8]) -> Result<VerifiedLicense, LicenseRejection> {
        let signed = open(&self.keys, envelope, KeyPurpose::License)?;
        let parsed = parse_license_payload(&signed.payload).map_err(LicenseRejection::Payload)?;
        Ok(VerifiedLicense {
            key_id: signed.key_id,
            envelope_sha256: Sha256::digest(envelope).into(),
            parsed,
        })
    }

    fn verify_srl(&self, envelope: &[u8]) -> Result<VerifiedSrl, LicenseRejection> {
        let signed = open(&self.keys, envelope, KeyPurpose::Srl)?;
        let parsed = parse_srl_payload(&signed.payload).map_err(LicenseRejection::Payload)?;
        Ok(VerifiedSrl {
            key_id: signed.key_id,
            parsed,
        })
    }
}
