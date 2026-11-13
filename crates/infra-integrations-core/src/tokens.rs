//! Where a driver gets the bearer token of a cloud destination (design §8.13, D19). The token
//! comes from the destination's own credential, never from host identity, and the driver never
//! sees how it was minted. The composition root hands the real chain in through
//! [`DriverDeps`](crate::DriverDeps), tests hand in a recorded one.

use std::fmt::Debug;

use futures_util::future::BoxFuture;
use litellm_util::secret::SecretValue;

/// Why no token was produced. Neither variant carries text from the credential chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum TokenError {
    /// The credential is malformed or refused: retrying cannot help.
    #[error("the credential cannot mint a token")]
    Refused,
    /// The token service could not be reached or answered with a failure.
    #[error("the token service is unavailable")]
    Unavailable,
}

pub trait CloudTokens: Debug + Send + Sync {
    /// A Google access token for `scope` from a service account key (its JSON).
    fn gcp<'a>(
        &'a self,
        service_account_json: &'a SecretValue,
        scope: &'a str,
    ) -> BoxFuture<'a, Result<SecretValue, TokenError>>;

    /// An Azure AD access token for `scope` from a service principal.
    fn azure<'a>(
        &'a self,
        tenant: &'a str,
        client_id: &'a str,
        client_secret: &'a SecretValue,
        scope: &'a str,
    ) -> BoxFuture<'a, Result<SecretValue, TokenError>>;
}
