//! Credential secrets at the application layer (§8.13).

pub mod credentials;
pub mod kek;
mod plaintext_cache;
mod team_sealer;

pub use credentials::{
    CredentialService, CredentialServiceError, OAUTH_REFRESH_WINDOW, OauthTokenError,
    OauthTokenVault, oauth_token_ttl,
};
pub use plaintext_cache::PlaintextCache;
pub use team_sealer::{SealError, TeamSealer};
