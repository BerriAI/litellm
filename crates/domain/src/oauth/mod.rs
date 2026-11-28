//! The gateway as an OAuth authorization server (design §8.10.12): redirect URI rules, PKCE,
//! client registration, grant families, scopes and the device flow. Pure rules, no I/O.

pub mod client;
pub mod device;
pub mod grant;
pub mod pkce;
pub mod redirect;
pub mod scope;
