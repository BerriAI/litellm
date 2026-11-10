#![deny(warnings)]
#![forbid(unsafe_code)]
//! Offline signing of license and revocation-list envelopes (§8.17.11). Used only by
//! `xtask license`; never a dependency of the server or any runtime crate.

mod pkcs11;
mod sign;

pub use pkcs11::Pkcs11Signer;
pub use sign::{Ed25519Signer, SignError, sign_license, sign_srl};
