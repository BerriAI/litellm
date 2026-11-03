#![deny(warnings)]
#![forbid(unsafe_code)]
//! Local-account crypto and breach lookup (§8.21.10): argon2id password hashing and the HIBP
//! k-anonymity range query.

mod hibp;
mod password;

pub use hibp::HibpClient;
pub use password::Argon2Hasher;
