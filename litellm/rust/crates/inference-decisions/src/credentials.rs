//! Credentials the host mints for a call that has no key of its own

use futures_util::future::BoxFuture;
pub use litellm_llms::base_llm::decisions::transformation::HostCredential;
use litellm_secret_value::SecretValue;

use crate::{Error, prepare::PreparedCall, provider::DecisionsProvider};

pub type Headers = Vec<(String, String)>;

/// The request a host signs, as it is about to be sent
pub struct UnsignedRequest<'a> {
    pub api_base: &'a str,
    pub url: &'a str,
    pub headers: &'a [(String, String)],
    pub body: &'a [u8],
    pub has_api_key: bool,
}

/// The credential flows the route leaves to its host. Each answers `None` for a call it has
/// nothing to add to
pub trait HostCredentials: Send + Sync {
    /// The key for a call that names none
    fn api_key<'a>(
        &'a self,
        provider: DecisionsProvider,
        api_base: &'a str,
    ) -> BoxFuture<'a, Result<Option<SecretValue>, Error>>;

    /// The auth headers of a call that still has neither a key nor a login once it passed every check
    fn auth_headers(
        &self,
        provider: DecisionsProvider,
    ) -> BoxFuture<'_, Result<Option<Headers>, Error>>;

    /// All of a request's headers, signed over the bytes it sends
    fn sign<'a>(
        &'a self,
        provider: DecisionsProvider,
        request: UnsignedRequest<'a>,
    ) -> BoxFuture<'a, Result<Option<Headers>, Error>>;
}

pub(crate) async fn authorized(
    mut call: PreparedCall,
    host: Option<&dyn HostCredentials>,
) -> Result<PreparedCall, Error> {
    if let (None, true, Some(host)) = (&call.api_key, call.auth_headers.is_empty(), host) {
        call.auth_headers = host.auth_headers(call.provider).await?.unwrap_or_default();
    }
    Ok(call)
}
