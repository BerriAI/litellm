use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use rand::RngCore as _;
use sha2::{Digest, Sha256};

const VERIFIER_BYTES: usize = 32;

/// An RFC 7636 code verifier: 32 random bytes, base64url without padding.
pub struct Verifier(String);

impl Verifier {
    pub fn generate() -> Verifier {
        let mut bytes = [0u8; VERIFIER_BYTES];
        rand::thread_rng().fill_bytes(&mut bytes);
        Verifier(URL_SAFE_NO_PAD.encode(bytes))
    }

    pub fn from_text(text: &str) -> Verifier {
        Verifier(text.to_owned())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// The `S256` challenge: base64url of the SHA-256 of the verifier.
pub fn challenge_s256(verifier: &Verifier) -> String {
    URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_str().as_bytes()))
}

/// 32 random bytes as base64url, for the `state` parameter.
pub fn random_state() -> String {
    Verifier::generate().0
}
