#![deny(warnings)]
#![forbid(unsafe_code)]
//! Local-account crypto and breach lookup (§8.21.10): argon2id password hashing and the HIBP
//! k-anonymity range query; the signed auth and SSO webhook client (§8.21.8).

mod hibp;
mod password;
mod webhook;

pub use hibp::HibpClient;
pub use password::Argon2Hasher;
pub use webhook::HttpWebhookClient;
