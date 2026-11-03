#![deny(warnings)]
#![forbid(unsafe_code)]
//! Ed25519 verification of license and revocation-list envelopes against the trusted key set
//! compiled into the binary (§8.17.3, §8.17.8, §8.17.11).

mod envelope;
mod keys;
mod verifier;

pub use keys::{KeySetError, TrustedKey, TrustedKeys};
pub use verifier::Ed25519Verifier;
