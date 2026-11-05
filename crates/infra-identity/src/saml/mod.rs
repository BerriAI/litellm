//! SAML 2.0 service provider (design §8.21.4, adr_034): the pre-parse guard and algorithm tables,
//! the identity provider and service provider metadata, the redirect-binding `AuthnRequest`, and
//! the verifier that turns a signed response into a login identity.

mod assertion;
pub mod guard;
pub(crate) mod metadata;
mod request;
mod verifier;

pub use assertion::{ExtractedAssertion, to_verified_assertion};
pub use verifier::BergshamraSamlVerifier;
