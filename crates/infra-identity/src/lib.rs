#![deny(warnings)]
#![forbid(unsafe_code)]
//! Local-account crypto and breach lookup (§8.21.10): argon2id password hashing and the HIBP
//! k-anonymity range query; the signed auth and SSO webhook client (§8.21.8); the OpenID Connect
//! authorization code flow with its id-token verification (§8.21.4); the SAML 2.0 service
//! provider (§8.21.4, adr_034); and API JWT verification and OAuth2 introspection (§8.21.8).

mod gateway_tokens;
mod hibp;
mod http_bridge;
mod introspection;
mod jwks_cache;
mod jwt;
mod oidc;
mod password;
pub mod saml;
mod webhook;

pub use gateway_tokens::{
    GatewayKeys, GatewayTokenSigner, GatewayTokenVerifier, KeyLoadError, KeyRingError,
};
pub use hibp::HibpClient;
pub use introspection::{HttpIntrospector, IntrospectionSettings};
pub use jwt::{JwtSettings, JwtVerifier};
pub use oidc::{OidcSettings, OpenIdClient};
pub use password::Argon2Hasher;
pub use webhook::HttpWebhookClient;
